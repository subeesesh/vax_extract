// Runs the browser OCR port (device/web/ocr.js) in Node on the exact pixels the server decodes,
// and writes a bundle that tools/device_tokens.py compares with the server's own reading:
//
//   python tools/device_tokens.py dump complete_test_doc --out device_ref
//   python tools/device_tokens.py pixels complete_test_doc --out pixels
//   node tools/web_ocr_check.mjs --deps <dir with node_modules: onnxruntime-web, @techstark/opencv-js, clipper-lib>
//        --models <rapidocr models dir> --pixels pixels --out web_bundle.json [--only name-substring]
//   python tools/device_tokens.py compare device_ref web_bundle.json --show 10
//
// PDFs (text layer or rendered + OCR, device/web/pdf.js; deps also need @embedpdf/pdfium):
//   node tools/web_ocr_check.mjs ... --pdfs <folder of .pdf> [--pixels pixels]
import { readFileSync, writeFileSync, readdirSync } from "node:fs";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, all) => (v.startsWith("--") ? [...a, [v.slice(2), all[i + 1]]] : a), []));
for (const k of ["deps", "models", "out"]) if (!args[k]) { console.error(`missing --${k}`); process.exit(2); }
if (!args.pixels && !args.pdfs) { console.error("missing --pixels or --pdfs"); process.exit(2); }

const require = createRequire(join(resolve(args.deps), "package.json"));
const ort = require("onnxruntime-web");
let cv = require("@techstark/opencv-js");
if (cv instanceof Promise) cv = await cv;
else if (!cv.Mat) await new Promise((r) => { cv.onRuntimeInitialized = r; });
const Clipper = require("clipper-lib");
ort.env.wasm.numThreads = Number(args.threads || 1);

const here = new URL("../device/web/ocr.js", import.meta.url);
const { createOcr } = await import(here.href);
const ocr = await createOcr({
  ort, cv, Clipper,
  det: readFileSync(join(args.models, "PP-OCRv6_det_small.onnx")),
  rec: readFileSync(join(args.models, "PP-OCRv6_rec_small.onnx")),
  keys: JSON.parse(readFileSync(args.keys || join(args.pixels, "rec_keys.json"), "utf8")),
});

const bundle = {};
const names = !args.pixels ? [] : readdirSync(args.pixels).filter((f) => f.endsWith(".frames.json")).map((f) => f.slice(0, -".frames.json".length))
  .filter((n) => !args.only || n.includes(args.only));
for (const name of names) {
  const frames = JSON.parse(readFileSync(join(args.pixels, `${name}.frames.json`), "utf8"));
  const pages = [];
  let total = 0;
  for (let i = 0; i < frames.length; i++) {
    const [width, height] = frames[i];
    const data = new Uint8Array(readFileSync(join(args.pixels, `${name}.f${i}.rgb`)));
    const page = await ocr.readPage({ data, width, height, channels: 3 });
    total += page.times.total;
    if (args.times) console.log(`  page ${i}: pre ${page.times.pre.toFixed(0)} ms, det ${page.times.det.toFixed(0)} ms, rec ${page.times.rec.toFixed(0)} ms${page.times.rotated ? " (rotated)" : ""}`);
    const { times, ...rest } = page;
    pages.push(rest);
  }
  bundle[name] = { version: 1, kind: "image", engine: "ocr.js/node-wasm", ocrSeconds: +(total / 1000).toFixed(3), pages };
  console.log(`${name}: ${pages.reduce((a, p) => a + p.tokens.length, 0)} tokens, ${(total / 1000).toFixed(2)} s`);
}
let nPdf = 0;
if (args.pdfs) {
  const { init } = await import(pathToFileURL(require.resolve("@embedpdf/pdfium")).href);
  const wasm = readFileSync(join(resolve(args.deps), "node_modules/@embedpdf/pdfium/dist/pdfium.wasm"));
  const pdfium = await init({ wasmBinary: wasm });
  const { createPdfReader } = await import(new URL("../device/web/pdf.js", import.meta.url).href);
  const reader = createPdfReader({ pdfium, ocr });
  const pdfs = readdirSync(args.pdfs).filter((f) => f.toLowerCase().endsWith(".pdf") && (!args.only || f.includes(args.only))).sort();
  for (const name of pdfs) {
    const { times, ...doc } = await reader.readPdf(new Uint8Array(readFileSync(join(args.pdfs, name))));
    bundle[name] = { ...doc, engine: "pdf.js+ocr.js/node-wasm" };
    nPdf++;
    console.log(`${name}: ${doc.pages.map((p) => p.source).join(",")}, ${doc.pages.reduce((a, p) => a + p.tokens.length, 0)} tokens, ${doc.ocrSeconds.toFixed(2)} s`);
  }
}
writeFileSync(args.out, JSON.stringify(bundle));
console.log(`${names.length + nPdf} files -> ${args.out}`);
