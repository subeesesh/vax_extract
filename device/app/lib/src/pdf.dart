// PDF -> pages of docs/TOKEN_SPEC.md, the server's ingest.load step for step, on PDFium (pdfium_dart FFI):
//   - a page whose text layer has >= minWords words, is not mostly invisible text (a scanner's OCR layer) and
//     does not decode letter-shifted is sent as words: {source: text_layer, tokens: [{text, box, line, style}]}
//   - any other page is rendered at 200 dpi and read with VaxOcr: {source: ocr, ...}
// The same PDFium calls as the web port (device/web/pdf.js), so both platforms read alike.
// Android, Windows, Linux, macOS: PDFium comes from pdfium_dart's build hook. iOS: add pdfium_flutter.
import 'dart:ffi' as ffi;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:pdfium_dart/pdfium_dart.dart';

import 'ocr.dart';

/// ingest.letters_look_shifted: words decoded through a font without a usable character map.
bool lettersLookShifted(String text) {
  final letters = text.toLowerCase().runes.where((c) => c >= 0x61 && c <= 0x7a).toList();
  if (letters.length < 150) return false;
  return letters.where((c) => 'aeiou'.codeUnits.contains(c)).length / letters.length < 0.2;
}

class PdfWord {
  String text;
  List<double> box; // [x0, y0, x1, y1], PDF points, origin top left
  final int line;
  final List<num> style; // [font size, 0xRRGGBB]
  PdfWord(this.text, this.box, this.line, this.style);
  Map<String, Object> toJson() => {'text': text, 'box': box, 'line': line, 'style': style};
}

class PdfReadTimes {
  double text = 0, render = 0, ocr = 0, total = 0; // ms
}

class PdfRead {
  final List<Map<String, Object>> pages;
  final PdfReadTimes times;
  PdfRead(this.pages, this.times);

  /// A document of docs/TOKEN_SPEC.md.
  Map<String, Object> toJson({String engine = 'vax_ocr/pdfium'}) =>
      {'version': 1, 'kind': 'pdf', 'engine': engine, 'ocrSeconds': times.total / 1000, 'pages': pages};
}

class VaxPdf {
  final PDFium _p;
  final VaxOcr ocr;
  final int minWords, maxPages, maxTextPages, dpi;

  VaxPdf(this.ocr, {String? pdfiumPath, this.minWords = 15, this.maxPages = 10, this.maxTextPages = 50, this.dpi = 200})
      : _p = getPdfium(modulePath: pdfiumPath) {
    _p.FPDF_InitLibrary();
  }

  ({List<PdfWord> words, int invisible, int chars, String text}) _textLayer(FPDF_PAGE page) {
    final h = _p.FPDF_GetPageHeightF(page);
    final tp = _p.FPDFText_LoadPage(page);
    final rect = calloc<FS_RECTF>();
    final r = calloc<ffi.UnsignedInt>(), g = calloc<ffi.UnsignedInt>(), b = calloc<ffi.UnsignedInt>(), a = calloc<ffi.UnsignedInt>();
    final words = <PdfWord>[];
    final all = StringBuffer();
    var invisible = 0, chars = 0, line = 0;
    var newLine = false;
    PdfWord? cur;
    void end() {
      if (cur != null) words.add(cur!);
      cur = null;
    }

    try {
      final n = _p.FPDFText_CountChars(tp);
      for (var i = 0; i < n; i++) {
        final u = _p.FPDFText_GetUnicode(tp, i);
        if (u == 13 || u == 10) {
          end();
          newLine = true;
          all.write('\n');
          continue;
        }
        if (u == 0 || u == 32 || u == 9 || u == 0xa0 || u == 0xfffe || u == 0xffff) {
          end();
          all.write(' ');
          continue;
        }
        chars++;
        final obj = _p.FPDFText_GetTextObject(tp, i);
        if (obj != ffi.nullptr &&
            _p.FPDFTextObj_GetTextRenderMode(obj) == FPDF_TEXT_RENDERMODE.FPDF_TEXTRENDERMODE_INVISIBLE) {
          invisible++;
        }
        if (_p.FPDFText_GetLooseCharBox(tp, i, rect) == 0) continue;
        final box = [rect.ref.left, h - rect.ref.top, rect.ref.right, h - rect.ref.bottom];
        final ch = String.fromCharCode(u);
        all.write(ch);
        if (newLine) {
          end();
          line++;
          newLine = false;
        }
        if (cur == null) {
          var color = 0;
          if (_p.FPDFText_GetFillColor(tp, i, r, g, b, a) != 0) color = (r.value << 16) | (g.value << 8) | b.value;
          final size = (_p.FPDFText_GetFontSize(tp, i) * 10).round() / 10;
          cur = PdfWord(ch, box, line, [size, color]);
        } else {
          final c = cur!;
          c.text += ch;
          c.box = [
            c.box[0] < box[0] ? c.box[0] : box[0],
            c.box[1] < box[1] ? c.box[1] : box[1],
            c.box[2] > box[2] ? c.box[2] : box[2],
            c.box[3] > box[3] ? c.box[3] : box[3],
          ];
        }
      }
      end();
    } finally {
      for (final p in [r, g, b, a]) {
        calloc.free(p);
      }
      calloc.free(rect);
      _p.FPDFText_ClosePage(tp);
    }
    return (words: words, invisible: invisible, chars: chars, text: all.toString());
  }

  /// The page drawn on white at `dpi` as RGB bytes (as the server renders it: ingest._render_rgb, annotations included).
  (Uint8List, int, int) _render(FPDF_PAGE page) {
    final z = dpi / 72;
    final w = (_p.FPDF_GetPageWidthF(page) * z - 1e-3).ceil(), h = (_p.FPDF_GetPageHeightF(page) * z - 1e-3).ceil();
    final bmp = _p.FPDFBitmap_Create(w, h, 0);
    try {
      _p.FPDFBitmap_FillRect(bmp, 0, 0, w, h, 0xffffffff);
      _p.FPDF_RenderPageBitmap(bmp, page, 0, 0, w, h, 0, 0x01 /* FPDF_ANNOT */);
      final stride = _p.FPDFBitmap_GetStride(bmp);
      final src = _p.FPDFBitmap_GetBuffer(bmp).cast<ffi.Uint8>().asTypedList(stride * h);
      final rgb = Uint8List(w * h * 3);
      for (var y = 0; y < h; y++) {
        for (var x = 0, s = y * stride, d = y * w * 3; x < w; x++, s += 4, d += 3) {
          rgb[d] = src[s + 2];
          rgb[d + 1] = src[s + 1];
          rgb[d + 2] = src[s]; // BGRx -> RGB
        }
      }
      return (rgb, w, h);
    } finally {
      _p.FPDFBitmap_Destroy(bmp);
    }
  }

  /// Reads a PDF: text-layer pages as words, the rest rendered and OCR'd.
  Future<PdfRead> read(Uint8List bytes) async {
    final total = Stopwatch()..start();
    final times = PdfReadTimes();
    final mem = calloc<ffi.Uint8>(bytes.length);
    mem.asTypedList(bytes.length).setAll(0, bytes);
    final doc = _p.FPDF_LoadMemDocument(mem.cast(), bytes.length, ffi.nullptr);
    if (doc == ffi.nullptr) {
      calloc.free(mem);
      throw StateError('PDFium could not open the PDF (error ${_p.FPDF_GetLastError()})');
    }
    final pages = <Map<String, Object>>[];
    var nOcr = 0;
    try {
      final count = _p.FPDF_GetPageCount(doc);
      for (var i = 0; i < count && i < maxTextPages; i++) {
        final page = _p.FPDF_LoadPage(doc, i);
        try {
          var sw = Stopwatch()..start();
          final tl = _textLayer(page);
          times.text += sw.elapsedMicroseconds / 1000;
          final usable = !(tl.chars > 0 && tl.invisible > tl.chars / 2) && !lettersLookShifted(tl.text);
          if (tl.words.length >= minWords && usable) {
            pages.add({
              'source': 'text_layer',
              'width': _p.FPDF_GetPageWidthF(page),
              'height': _p.FPDF_GetPageHeightF(page),
              'tokens': [for (final w in tl.words) w.toJson()],
            });
            continue;
          }
          if (nOcr >= maxPages) continue;
          nOcr++;
          sw = Stopwatch()..start();
          final (px, w, h) = _render(page);
          times.render += sw.elapsedMicroseconds / 1000;
          sw = Stopwatch()..start();
          final read = await ocr.readPage(px, w, h, channels: 3);
          times.ocr += sw.elapsedMicroseconds / 1000;
          pages.add(read.toJson());
        } finally {
          _p.FPDF_ClosePage(page);
        }
      }
    } finally {
      _p.FPDF_CloseDocument(doc);
      calloc.free(mem);
    }
    times.total = total.elapsedMicroseconds / 1000;
    return PdfRead(pages, times);
  }
}
