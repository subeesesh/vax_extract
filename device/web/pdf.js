// PDF -> pages of docs/TOKEN_SPEC.md, the server's ingest.load step for step, on PDFium (WebAssembly):
//   - a page whose text layer has >= minWords words, is not mostly invisible text (a scanner's OCR layer) and
//     does not decode letter-shifted is sent as words: {source: "text_layer", tokens: [{text, box, line, style}]}
//   - any other page is rendered at 200 dpi and read with the OCR port: {source: "ocr", ...}
// Word boxes are PDF points with the origin at the top left (as the server reads them). `line` ids let the server
// rejoin a table cell wrapped inside an open parenthesis; `style` is [font size, 0xRRGGBB fill colour].
// The Flutter port (device/app/lib/src/pdf.dart) does the same with the same PDFium calls.
//
//   import { init } from "@embedpdf/pdfium";
//   const pdfium = await init({ wasmBinary });            // or { locateFile: () => "/vendor/pdfium.wasm" }
//   const reader = createPdfReader({ pdfium, ocr });       // ocr: createOcr(...) from ocr.js
//   const doc = await reader.readPdf(bytes);               // {version, kind: "pdf", pages, ocrSeconds}

const now = () => (globalThis.performance ? performance.now() : Date.now());
const INVISIBLE = 3; // FPDF_TEXTRENDERMODE_INVISIBLE
const FPDF_ANNOT = 0x01;

/** ingest.letters_look_shifted: words decoded through a font without a usable character map. */
export function lettersLookShifted(text) {
  const letters = [...text.toLowerCase()].filter((c) => c >= "a" && c <= "z");
  return letters.length >= 150 && letters.filter((c) => "aeiou".includes(c)).length / letters.length < 0.2;
}

export function createPdfReader({ pdfium, ocr, minWords = 15, maxPages = 10, maxTextPages = 50, dpi = 200 }) {
  const P = pdfium;
  const M = pdfium.pdfium;
  if (P.PDFiumExt_Init) P.PDFiumExt_Init(); else P.FPDF_InitLibrary();
  const malloc = (n) => M.wasmExports.malloc(n);
  const free = (p) => M.wasmExports.free(p);
  const f32 = (p) => M.getValue(p, "float");
  const u32 = (p) => M.getValue(p, "i32") >>> 0;

  /** Words of one page's text layer + how many characters are drawn invisibly. */
  function textLayer(page) {
    const H = P.FPDF_GetPageHeightF(page);
    const tp = P.FPDFText_LoadPage(page);
    const words = [];
    let invisible = 0, chars = 0, line = 0, newLine = false, cur = null, all = "";
    const rect = malloc(16), rgba = malloc(16);
    const end = () => { if (cur) { words.push(cur); cur = null; } };
    try {
      const n = P.FPDFText_CountChars(tp);
      for (let i = 0; i < n; i++) {
        const u = P.FPDFText_GetUnicode(tp, i);
        if (u === 13 || u === 10) { end(); newLine = true; all += "\n"; continue; }
        if (u === 0 || u === 32 || u === 9 || u === 0xa0 || u === 0xfffe || u === 0xffff) { end(); all += " "; continue; }
        chars++;
        const obj = P.FPDFText_GetTextObject ? P.FPDFText_GetTextObject(tp, i) : 0;
        if (obj && P.FPDFTextObj_GetTextRenderMode(obj) === INVISIBLE) invisible++;
        if (!P.FPDFText_GetLooseCharBox(tp, i, rect)) continue;
        const left = f32(rect), top = f32(rect + 4), right = f32(rect + 8), bottom = f32(rect + 12);
        const box = [left, H - top, right, H - bottom];
        const ch = String.fromCodePoint(u);
        all += ch;
        if (newLine) { end(); line++; newLine = false; }
        if (!cur) {
          let color = 0;
          if (P.FPDFText_GetFillColor(tp, i, rgba, rgba + 4, rgba + 8, rgba + 12)) {
            color = (u32(rgba) << 16) | (u32(rgba + 4) << 8) | u32(rgba + 8);
          }
          const size = Math.round(P.FPDFText_GetFontSize(tp, i) * 10) / 10;
          cur = { text: ch, box, line, style: [size, color] };
        } else {
          cur.text += ch;
          cur.box = [Math.min(cur.box[0], box[0]), Math.min(cur.box[1], box[1]),
            Math.max(cur.box[2], box[2]), Math.max(cur.box[3], box[3])];
        }
      }
      end();
    } finally { free(rect); free(rgba); P.FPDFText_ClosePage(tp); }
    return { words, invisible, chars, text: all };
  }

  /** The page drawn on white at `dpi`, as RGB bytes (as the server renders it: ingest._render_rgb, annotations included). */
  function render(page) {
    const z = dpi / 72;
    const w = Math.ceil(P.FPDF_GetPageWidthF(page) * z - 1e-3), h = Math.ceil(P.FPDF_GetPageHeightF(page) * z - 1e-3);
    const bmp = P.FPDFBitmap_Create(w, h, 0);
    try {
      P.FPDFBitmap_FillRect(bmp, 0, 0, w, h, 0xffffffff);
      P.FPDF_RenderPageBitmap(bmp, page, 0, 0, w, h, 0, FPDF_ANNOT);
      const buf = P.FPDFBitmap_GetBuffer(bmp), stride = P.FPDFBitmap_GetStride(bmp);
      const src = M.HEAPU8, rgb = new Uint8Array(w * h * 3);
      for (let y = 0; y < h; y++) {
        for (let x = 0, s = buf + y * stride, d = y * w * 3; x < w; x++, s += 4, d += 3) {
          rgb[d] = src[s + 2]; rgb[d + 1] = src[s + 1]; rgb[d + 2] = src[s]; // BGRx -> RGB
        }
      }
      return { data: rgb, width: w, height: h, channels: 3 };
    } finally { P.FPDFBitmap_Destroy(bmp); }
  }

  /** bytes: Uint8Array of a PDF -> {version, kind: "pdf", pages, ocrSeconds, times}. */
  async function readPdf(bytes) {
    const t0 = now();
    const mem = malloc(bytes.length);
    M.HEAPU8.set(bytes, mem);
    const doc = P.FPDF_LoadMemDocument(mem, bytes.length, "");
    if (!doc) { free(mem); throw new Error(`PDFium could not open the PDF (error ${P.FPDF_GetLastError()})`); }
    const pages = [], times = { text: 0, render: 0, ocr: 0 };
    let nOcr = 0;
    try {
      const count = P.FPDF_GetPageCount(doc);
      for (let i = 0; i < count && i < maxTextPages; i++) {
        const page = P.FPDF_LoadPage(doc, i);
        try {
          let t = now();
          const tl = textLayer(page);
          times.text += now() - t;
          const usable = !(tl.chars && tl.invisible > tl.chars / 2) && !lettersLookShifted(tl.text);
          if (tl.words.length >= minWords && usable) {
            pages.push({ source: "text_layer", width: P.FPDF_GetPageWidthF(page), height: P.FPDF_GetPageHeightF(page),
              tokens: tl.words });
            continue;
          }
          if (nOcr >= maxPages) continue;
          nOcr++;
          t = now();
          const px = render(page);
          times.render += now() - t;
          t = now();
          const { times: _t, ...read } = await ocr.readPage(px);
          times.ocr += now() - t;
          pages.push(read);
        } finally { P.FPDF_ClosePage(page); }
      }
    } finally { P.FPDF_CloseDocument(doc); free(mem); }
    return { version: 1, kind: "pdf", pages, ocrSeconds: +((now() - t0) / 1000).toFixed(3), times };
  }

  return { readPdf };
}
