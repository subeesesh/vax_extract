// Flutter port of the server's OCR reading of one image page, step for step (same as the browser's ocr.js):
//   vaxextract/preprocess.py (downscale, illumination, deskew)  ->  vaxextract/ocr.py (detector size)
//   ->  RapidOCR 3.10 (PP-OCRv6 small det + rec, no angle classifier)  ->  vaxextract/ingest.py (sideways retry)
// Output: tokens in docs/TOKEN_SPEC.md format ({text, poly, conf}).
// Where numpy computes in float32 or rounds half to even, this file does the same: the server's layout regroups
// rows on sub-pixel box shifts, so "close" is not good enough. Check changes with tools/device_tokens.py compare.
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

import 'clipper_offset.dart';

const _preMaxSide = 2400; // preprocess.py
const _detLimit = 960, _detLimitTall = 1440, _tallRatio = 1.6; // ocr.py
const _rapidMaxSide = 2000, _rapidMinSide = 30; // RapidOCR Global
const _padMinHeight = 30, _padWhRatio = 8;
const _thresh = 0.3, _boxThresh = 0.5, _unclipRatio = 1.6, _maxCandidates = 1000, _minSize = 3;
const _recH = 48, _recW = 320, _recBatch = 6, _textScore = 0.5;
const _sortYThreshold = 10;

final _f32buf = Float32List(1);

/// Round to float32, as numpy float32 arithmetic does.
double f32(num x) {
  _f32buf[0] = x.toDouble();
  return _f32buf[0];
}

/// Python round() / np.round(): half to even.
double roundEven(double x) {
  if ((x - x.truncateToDouble()).abs() == 0.5) return 2 * (x / 2).roundToDouble();
  return x.roundToDouble();
}

typedef Pt = (double, double);

class OcrToken {
  final String text;
  final List<Pt> poly;
  final double conf;
  OcrToken(this.text, this.poly, this.conf);

  Map<String, Object> toJson() => {
        'text': text,
        'poly': [for (final p in poly) [p.$1, p.$2]],
        'conf': conf,
      };
}

class OcrTimes {
  double pre = 0, det = 0, rec = 0, total = 0;
  bool rotated = false;
  Map<String, Object> toJson() =>
      {'pre_ms': pre.round(), 'det_ms': det.round(), 'rec_ms': rec.round(), 'total_ms': total.round(), 'rotated': rotated};
}

class OcrPage {
  final int width, height; // of the cleaned page the coordinates refer to
  final List<OcrToken> tokens;
  final OcrTimes times;
  OcrPage(this.width, this.height, this.tokens, this.times);

  /// A page of docs/TOKEN_SPEC.md.
  Map<String, Object> toJson() =>
      {'source': 'ocr', 'width': width, 'height': height, 'tokens': [for (final t in tokens) t.toJson()]};
}

class VaxOcr {
  final OrtSession _det, _rec;
  final List<String> _chars;
  int _limit = _detLimit;

  VaxOcr._(this._det, this._rec, List<String> keys) : _chars = ['blank', ...keys, ' '];

  /// detPath / recPath: the server's ONNX files (PP-OCRv6_det_small.onnx, PP-OCRv6_rec_small.onnx) on disk;
  /// keys: the recogniser's characters (GET /ocr-bench/models/rec_keys.json, or bundle the file).
  static Future<VaxOcr> create({
    required String detPath,
    required String recPath,
    required List<String> keys,
    List<OrtProvider> providers = const [OrtProvider.CPU],
    int? threads,
  }) async {
    final ort = OnnxRuntime();
    final opts = OrtSessionOptions(providers: providers, intraOpNumThreads: threads);
    final det = await ort.createSession(detPath, options: opts);
    final rec = await ort.createSession(recPath, options: opts);
    return VaxOcr._(det, rec, keys);
  }

  Future<void> close() async {
    await _det.close();
    await _rec.close();
  }

  // ------------------------------------------------------------- helpers
  static cv.Mat _rot90(cv.Mat src, int k) {
    // np.rot90(img, k): counter-clockwise
    final t = cv.transpose(src);
    final out = cv.flip(t, k == 1 ? 0 : 1);
    t.dispose();
    return out;
  }

  static cv.Mat _resize(cv.Mat src, int w, int h, [int interp = cv.INTER_LINEAR]) =>
      cv.resize(src, (w, h), interpolation: interp);

  // ------------------------------------------------------------- preprocess.py
  static double _estimateSkew(cv.Mat gray) {
    final h = gray.rows, w = gray.cols, s = 800 / math.max(h, w);
    final small = s < 1
        ? _resize(gray, math.max(1, (w * s).truncate()), math.max(1, (h * s).truncate()), cv.INTER_AREA)
        : gray;
    final (_, bw) = cv.threshold(small, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU);
    if (!identical(small, gray)) small.dispose();
    if (cv.countNonZero(bw) < 200) {
      bw.dispose();
      return 0;
    }
    final sh = bw.rows, sw = bw.cols;
    final centre = cv.Point2f(sw / 2, sh / 2);
    var best = 0.0, bestScore = -1.0;
    for (var i = 0; i < 41; i++) {
      // np.arange(-10, 10 + 1e-6, 0.5)
      final a = -10 + i * 0.5;
      final m = cv.getRotationMatrix2D(centre, a, 1.0);
      final rot = cv.warpAffine(bw, m, (sw, sh), flags: cv.INTER_NEAREST);
      m.dispose();
      final d = rot.data;
      double prev = 0, score = 0;
      for (var y = 0; y < sh; y++) {
        var sum = 0;
        for (var x = 0, o = y * sw; x < sw; x++) {
          sum += d[o + x];
        }
        if (y > 0) score += (sum - prev) * (sum - prev);
        prev = sum.toDouble();
      }
      rot.dispose();
      if (score > bestScore) {
        best = a;
        bestScore = score;
      }
    }
    bw.dispose();
    return best;
  }

  static cv.Mat _preprocess(cv.Mat src) {
    final h = src.rows, w = src.cols, scale = _preMaxSide / math.max(h, w);
    final small = scale < 1 ? _resize(src, (w * scale).truncate(), (h * scale).truncate(), cv.INTER_AREA) : src;
    final gray = cv.cvtColor(small, small.channels == 4 ? cv.COLOR_RGBA2GRAY : cv.COLOR_RGB2GRAY);
    if (!identical(small, src)) small.dispose();
    // normalize_illumination
    final k = cv.Mat.ones(15, 15, cv.MatType.CV_8UC1);
    final dil = cv.dilate(gray, k);
    final bg = cv.gaussianBlur(dil, (0, 0), 25);
    final norm = cv.divide(gray, bg, scale: 255);
    for (final m in [k, dil, bg, gray]) {
      m.dispose();
    }
    // deskew
    final a = _estimateSkew(norm);
    if (a.abs() < 0.3) return norm;
    final m = cv.getRotationMatrix2D(cv.Point2f(norm.cols / 2, norm.rows / 2), a, 1.0);
    final out = cv.warpAffine(norm, m, (norm.cols, norm.rows),
        flags: cv.INTER_CUBIC, borderMode: cv.BORDER_CONSTANT, borderValue: cv.Scalar.all(255));
    m.dispose();
    norm.dispose();
    return out;
  }

  // ------------------------------------------------------------- RapidOCR detector
  static (cv.Mat, int, int)? _resizeToMultiple32(cv.Mat img, double ratio) {
    final h = img.rows, w = img.cols;
    final rh = (roundEven((h * ratio).truncate() / 32) * 32).truncate();
    final rw = (roundEven((w * ratio).truncate() / 32) * 32).truncate();
    if (rh <= 0 || rw <= 0) return null;
    return (_resize(img, rw, rh), rh, rw);
  }

  static (List<Pt>, double) _miniBox(cv.VecPoint points) {
    final rect = cv.minAreaRect(points);
    final vp = rect.points;
    final p = [for (var i = 0; i < vp.length; i++) (f32(vp[i].x), f32(vp[i].y))];
    vp.dispose();
    // Python sorted(key=x): stable
    final idx = List<int>.generate(4, (i) => i)..sort((a, b) => p[a].$1.compareTo(p[b].$1) != 0 ? p[a].$1.compareTo(p[b].$1) : a - b);
    final s = [for (final i in idx) p[i]];
    final (i1, i4) = s[1].$2 > s[0].$2 ? (0, 1) : (1, 0);
    final (i2, i3) = s[3].$2 > s[2].$2 ? (2, 3) : (3, 2);
    final size = rect.size;
    final sside = math.min(size.width, size.height);
    rect.dispose();
    return ([s[i1], s[i2], s[i3], s[i4]], sside);
  }

  static double _boxScoreFast(cv.Mat pred, List<Pt> box) {
    final h = pred.rows, w = pred.cols;
    int clip(int v, int hi) => math.min(math.max(v, 0), hi);
    final xs = box.map((p) => p.$1), ys = box.map((p) => p.$2);
    final xmin = clip(xs.reduce(math.min).floor(), w - 1), xmax = clip(xs.reduce(math.max).ceil(), w - 1);
    final ymin = clip(ys.reduce(math.min).floor(), h - 1), ymax = clip(ys.reduce(math.max).ceil(), h - 1);
    final mask = cv.Mat.zeros(ymax - ymin + 1, xmax - xmin + 1, cv.MatType.CV_8UC1);
    final pts = cv.VecVecPoint.fromList([
      [for (final p in box) cv.Point(f32(p.$1 - xmin).truncate(), f32(p.$2 - ymin).truncate())]
    ]);
    cv.fillPoly(mask, pts, cv.Scalar.all(1));
    final roi = pred.region(cv.Rect(xmin, ymin, xmax - xmin + 1, ymax - ymin + 1));
    final score = cv.mean(roi, mask: mask).val1;
    mask.dispose();
    pts.dispose();
    roi.dispose();
    return score;
  }

  static List<(int, int)> _unclip(List<Pt> box) {
    double area = 0, length = 0; // shapely Polygon(box).area / .length
    for (var i = 0; i < 4; i++) {
      final (x0, y0) = box[i];
      final (x1, y1) = box[(i + 1) % 4];
      area += x0 * y1 - x1 * y0;
      length += math.sqrt((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0));
    }
    final distance = (area.abs() / 2) * _unclipRatio / length;
    // pyclipper: float coordinates truncate to integers
    return offsetRoundClosed([for (final p in box) (p.$1.truncate(), p.$2.truncate())], distance);
  }

  static List<(int, int)> _orderClockwise(List<(int, int)> pts) {
    // order_points_clockwise (stable sorts, as numpy's for 4 elements)
    final xs = List<int>.generate(4, (i) => i)..sort((a, b) => pts[a].$1 != pts[b].$1 ? pts[a].$1 - pts[b].$1 : a - b);
    final left = [pts[xs[0]], pts[xs[1]]]..sort((a, b) => a.$2 - b.$2);
    final right = [pts[xs[2]], pts[xs[3]]]..sort((a, b) => a.$2 - b.$2);
    return [left[0], right[0], right[1], left[1]];
  }

  static Future<(Float32List, List<int>)> _run(OrtSession s, Float32List data, List<int> shape) async {
    final input = await OrtValue.fromList(data, shape);
    final outs = await s.run({s.inputNames.first: input});
    await input.dispose();
    final out = outs[s.outputNames.first]!;
    final raw = await out.asFlattenedList();
    final dims = out.shape;
    for (final v in outs.values) {
      await v.dispose();
    }
    return (raw is Float32List ? raw : Float32List.fromList([for (final v in raw) (v as num).toDouble()]), dims);
  }

  Future<List<List<(int, int)>>> _detect(cv.Mat img) async {
    final h = img.rows, w = img.cols, limit = _limit;
    final ratio = math.max(h, w) > limit ? limit / (h > w ? h : w) : 1.0;
    final r = _resizeToMultiple32(img, ratio);
    if (r == null) return [];
    final (rimg, rh, rw) = r;
    final n = rh * rw, data = Float32List(3 * n), px = rimg.data;
    for (var i = 0; i < n; i++) {
      final v = f32((px[i] / 255 - 0.5) / 0.5);
      data[i] = v;
      data[n + i] = v;
      data[2 * n + i] = v;
    }
    rimg.dispose();
    final (prob, dims) = await _run(_det, data, [1, 3, rh, rw]);
    final hh = dims[2], ww = dims[3];

    final pred = cv.Mat.zeros(hh, ww, cv.MatType.CV_32FC1);
    pred.data.buffer.asFloat32List(pred.data.offsetInBytes, hh * ww).setAll(0, prob.sublist(0, hh * ww));
    final seg = cv.Mat.zeros(hh, ww, cv.MatType.CV_8UC1), sd = seg.data;
    for (var i = 0; i < hh * ww; i++) {
      if (prob[i] > _thresh) sd[i] = 1;
    }
    final k = cv.Mat.ones(2, 2, cv.MatType.CV_8UC1);
    final mask = cv.dilate(seg, k), md = mask.data;
    for (var i = 0; i < hh * ww; i++) {
      md[i] = md[i] * 255;
    }
    final (contours, hier) = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);
    for (final m in [seg, k, mask]) {
      m.dispose();
    }
    hier.dispose();

    final boxes = <List<(int, int)>>[];
    for (var c = 0, nc = math.min(contours.length, _maxCandidates); c < nc; c++) {
      final (box, sside) = _miniBox(contours[c]);
      if (sside < _minSize) continue;
      if (_boxThresh > _boxScoreFast(pred, box)) continue;
      final exp = _unclip(box);
      if (exp.length < 3) continue;
      final ev = cv.VecPoint.fromList([for (final p in exp) cv.Point(p.$1, p.$2)]);
      final (mb, ms) = _miniBox(ev);
      ev.dispose();
      if (ms < _minSize + 2) continue;
      final scaled = [
        for (final (x, y) in mb)
          (
            math.min(math.max(roundEven(f32(f32(x / ww) * w)), 0), w.toDouble()).toInt(),
            math.min(math.max(roundEven(f32(f32(y / hh) * h)), 0), h.toDouble()).toInt(),
          )
      ];
      final b = [
        for (final (x, y) in _orderClockwise(scaled)) (math.min(math.max(x, 0), w - 1), math.min(math.max(y, 0), h - 1))
      ];
      final bw = math.sqrt(math.pow(b[0].$1 - b[1].$1, 2) + math.pow(b[0].$2 - b[1].$2, 2)).truncate();
      final bh = math.sqrt(math.pow(b[0].$1 - b[3].$1, 2) + math.pow(b[0].$2 - b[3].$2, 2)).truncate();
      if (bw <= 3 || bh <= 3) continue;
      boxes.add(b);
    }
    pred.dispose();
    contours.dispose();
    // TextDetector.sorted_boxes: stable by y of the first point, then lines (dy >= 10) left to right
    final order = List<int>.generate(boxes.length, (i) => i)
      ..sort((a, b) => boxes[a][0].$2 != boxes[b][0].$2 ? boxes[a][0].$2 - boxes[b][0].$2 : a - b);
    final byY = [for (final i in order) boxes[i]];
    var line = 0;
    final keyed = <(List<(int, int)>, int, int)>[];
    for (var i = 0; i < byY.length; i++) {
      if (i > 0 && byY[i][0].$2 - byY[i - 1][0].$2 >= _sortYThreshold) line++;
      keyed.add((byY[i], line, i));
    }
    keyed.sort((a, b) => a.$2 != b.$2
        ? a.$2 - b.$2
        : a.$1[0].$1 != b.$1[0].$1
            ? a.$1[0].$1 - b.$1[0].$1
            : a.$3 - b.$3);
    return [for (final k in keyed) k.$1];
  }

  // ------------------------------------------------------------- RapidOCR recogniser
  static cv.Mat _cropRotated(cv.Mat img, List<(int, int)> b) {
    int nrm((int, int) p, (int, int) q) =>
        f32(math.sqrt(math.pow(p.$1 - q.$1, 2) + math.pow(p.$2 - q.$2, 2))).truncate();
    final cw = math.max(nrm(b[0], b[1]), nrm(b[2], b[3])), ch = math.max(nrm(b[0], b[3]), nrm(b[1], b[2]));
    final src = cv.VecPoint2f.fromList([for (final p in b) cv.Point2f(p.$1.toDouble(), p.$2.toDouble())]);
    final dst = cv.VecPoint2f.fromList([
      cv.Point2f(0, 0), cv.Point2f(cw.toDouble(), 0), cv.Point2f(cw.toDouble(), ch.toDouble()), cv.Point2f(0, ch.toDouble())
    ]);
    final m = cv.getPerspectiveTransform2f(src, dst);
    final out = cv.warpPerspective(img, m, (cw, ch), flags: cv.INTER_CUBIC, borderMode: cv.BORDER_REPLICATE);
    src.dispose();
    dst.dispose();
    m.dispose();
    if (out.rows / out.cols >= 1.5) {
      final r = _rot90(out, 1);
      out.dispose();
      return r;
    }
    return out;
  }

  Future<List<(String, double)>> _recognize(List<cv.Mat> crops) async {
    final ratios = [for (final m in crops) m.cols / m.rows];
    final order = List<int>.generate(crops.length, (i) => i)
      ..sort((a, b) => ratios[a] != ratios[b] ? ratios[a].compareTo(ratios[b]) : a - b);
    final res = List<(String, double)>.filled(crops.length, ('', 0));
    for (var beg = 0; beg < crops.length; beg += _recBatch) {
      final ids = order.sublist(beg, math.min(beg + _recBatch, crops.length));
      final maxWh = [_recW / _recH, ...ids.map((i) => ratios[i])].reduce(math.max);
      final imgW = (_recH * maxWh).truncate(), plane = _recH * imgW;
      final data = Float32List(ids.length * 3 * plane); // zero = the normalised padding
      for (var bi = 0; bi < ids.length; bi++) {
        final m = crops[ids[bi]], ratio = m.cols / m.rows;
        final rw = (_recH * ratio).ceil() > imgW ? imgW : (_recH * ratio).ceil();
        final r = _resize(m, rw, _recH), px = r.data, base = bi * 3 * plane;
        for (var y = 0; y < _recH; y++) {
          for (var x = 0; x < rw; x++) {
            final v = f32((px[y * rw + x] / 255 - 0.5) / 0.5), o = y * imgW + x;
            data[base + o] = v;
            data[base + plane + o] = v;
            data[base + 2 * plane + o] = v;
          }
        }
        r.dispose();
      }
      final (p, dims) = await _run(_rec, data, [ids.length, 3, _recH, imgW]);
      final t = dims[1], c = dims[2];
      for (var bi = 0; bi < ids.length; bi++) {
        // CTCLabelDecode, remove_duplicate=True, blank = 0
        final text = StringBuffer();
        final confs = <double>[];
        var prev = -1;
        for (var s = 0; s < t; s++) {
          var best = 0;
          var bp = double.negativeInfinity;
          for (var k = 0, o = (bi * t + s) * c; k < c; k++) {
            if (p[o + k] > bp) {
              bp = p[o + k];
              best = k;
            }
          }
          if (best != 0 && best != prev) {
            text.write(_chars[best]);
            confs.add((bp * 1e5).roundToDouble() / 1e5);
          }
          prev = best;
        }
        final mean = confs.isEmpty ? 0.0 : confs.reduce((a, b) => a + b) / confs.length;
        res[ids[bi]] = (text.toString(), (mean * 1e5).roundToDouble() / 1e5);
      }
    }
    return res;
  }

  // ------------------------------------------------------------- one RapidOCR call (ocr.py RapidEngine.run)
  Future<List<OcrToken>> _rapid(cv.Mat gray, OcrTimes times) async {
    final oriH = gray.rows, oriW = gray.cols;
    _limit = oriH > _tallRatio * oriW ? _detLimitTall : _detLimit;
    // resize_image_within_bounds (the second step's ratios replace the first's, as in RapidOCR)
    var img = gray;
    double ratioH = 1, ratioW = 1;
    if (math.max(img.rows, img.cols) > _rapidMaxSide) {
      final h = img.rows, w = img.cols;
      final (ri, rh, rw) = _resizeToMultiple32(img, _rapidMaxSide / (h > w ? h : w))!;
      img = ri;
      ratioH = h / rh;
      ratioW = w / rw;
    }
    if (math.min(img.rows, img.cols) < _rapidMinSide) {
      final h = img.rows, w = img.cols;
      final (ri, rh, rw) = _resizeToMultiple32(img, _rapidMinSide / (h < w ? h : w))!;
      if (!identical(img, gray)) img.dispose();
      img = ri;
      ratioH = h / rh;
      ratioW = w / rw;
    }
    // apply_vertical_padding
    var top = 0;
    if (img.rows <= _padMinHeight || img.cols / img.rows > _padWhRatio) {
      final newH = math.max(img.cols ~/ _padWhRatio, _padMinHeight) * 2;
      top = ((newH - img.rows).abs() / 2).truncate();
      final padded = cv.copyMakeBorder(img, top, top, 0, 0, cv.BORDER_CONSTANT, value: cv.Scalar.all(0));
      if (!identical(img, gray)) img.dispose();
      img = padded;
    }
    var sw = Stopwatch()..start();
    final boxes = await _detect(img);
    times.det += sw.elapsedMicroseconds / 1000;
    if (boxes.isEmpty) {
      if (!identical(img, gray)) img.dispose();
      return [];
    }
    sw = Stopwatch()..start();
    final crops = [for (final b in boxes) _cropRotated(img, b)];
    if (!identical(img, gray)) img.dispose();
    final texts = await _recognize(crops);
    for (final m in crops) {
      m.dispose();
    }
    times.rec += sw.elapsedMicroseconds / 1000;
    final rW = f32(ratioW), rH = f32(ratioH);
    final tokens = <OcrToken>[];
    for (var i = 0; i < boxes.length; i++) {
      final (text, conf) = texts[i];
      if (text.trim().isEmpty || conf < _textScore) continue;
      // map_boxes_to_original: float32 array op, the ratio rounds to float32 too; then clip
      final poly = [
        for (final (x, y) in boxes[i])
          (
            math.min(math.max(f32(x * rW), 0.0), oriW.toDouble()),
            math.min(math.max(f32(f32((y - top).toDouble()) * rH), 0.0), oriH.toDouble()),
          )
      ];
      tokens.add(OcrToken(text, poly, conf));
    }
    return tokens;
  }

  // ------------------------------------------------------------- ingest.py _ocr_once / _ocr_rgb
  Future<(List<OcrToken>, int, int)> _ocrOnce(cv.Mat src, OcrTimes times) async {
    final sw = Stopwatch()..start();
    final gray = _preprocess(src);
    times.pre += sw.elapsedMicroseconds / 1000;
    try {
      return (await _rapid(gray, times), gray.cols, gray.rows);
    } finally {
      gray.dispose();
    }
  }

  static bool _sideways(List<OcrToken> tokens) {
    final words = tokens.where((t) => t.text.trim().length >= 4).toList();
    final tall = words.where((t) {
      final xs = t.poly.map((p) => p.$1), ys = t.poly.map((p) => p.$2);
      return ys.reduce(math.max) - ys.reduce(math.min) > 1.5 * (xs.reduce(math.max) - xs.reduce(math.min));
    }).length;
    return words.length >= 5 && tall >= 0.5 * words.length;
  }

  static double _quality(List<OcrToken> t) => t.fold(0.0, (a, x) => a + x.conf * x.text.trim().length);

  /// Reads one page. `pixels`: RGB (channels 3) or RGBA (channels 4) bytes, row-major, EXIF rotation applied.
  Future<OcrPage> readPage(Uint8List pixels, int width, int height, {int channels = 4}) async {
    final times = OcrTimes();
    final sw = Stopwatch()..start();
    final src = cv.Mat.zeros(height, width, channels == 3 ? cv.MatType.CV_8UC3 : cv.MatType.CV_8UC4);
    src.data.setAll(0, pixels); // one copy; Mat.fromList goes element by element
    try {
      var best = await _ocrOnce(src, times);
      if (_sideways(best.$1)) {
        // read it turned both ways; keep the reading the recogniser is surest of
        times.rotated = true;
        for (final k in [1, 3]) {
          final turned = _rot90(src, k);
          final r = await _ocrOnce(turned, times);
          turned.dispose();
          if (_quality(r.$1) > _quality(best.$1)) best = r;
        }
      }
      times.total = sw.elapsedMicroseconds / 1000;
      return OcrPage(best.$2, best.$3, best.$1, times);
    } finally {
      src.dispose();
    }
  }
}
