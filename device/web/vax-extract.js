// One call for any website (plain page, Angular, React): read a vet record on this device, send only the words
// to the server, get the extraction JSON back. If the device can't read it (old browser, TIFF, out of memory,
// the server asks for another reading), the file is uploaded instead: the same answer, read on the server.
//
//   import { createExtractor } from "https://<server>/ocr-bench/vax-extract.js";
//   const vax = createExtractor({ api: "https://<server>" });     // api: "" when the page is on the same server
//   vax.warmUp();                                                   // optional: start the ~33 MB download early
//   const { result, via } = await vax.extract(file, { targets: ["Rabies", "Parvo"] });
//   // result: the same JSON as POST /api/extract; via: "device" or "upload"
//
// Multi-threaded reading needs the page to be cross-origin isolated (COOP: same-origin, COEP: require-corp);
// without it the device reads on one thread (slower, same result). Reading runs on the visitor's CPU (WASM);
// WebGPU is opt-in (ep: "webgpu"), not checked against the server yet.
import { createOcr } from "./ocr.js";
import { createPdfReader } from "./pdf.js";

const HERE = new URL(".", import.meta.url).href; // where this module (and vendor/, models/) is served from
const DEVICE_IMAGES = /\.(jpe?g|png|webp|bmp)$/i; // TIFF/GIF (multi-page) are read on the server
const IMAGE_TYPES = /^image\/(jpeg|png|webp|bmp)$/;

function loadScript(src) {
  return new Promise((resolve, reject) => {
    if ([...document.scripts].some((s) => s.src === src)) return resolve();
    const s = document.createElement("script");
    s.src = src; s.async = true; s.crossOrigin = "anonymous";
    s.onload = () => resolve(); s.onerror = () => reject(new Error(`could not load ${src}`));
    document.head.append(s);
  });
}

async function fetchCached(url) {
  let cache = null;
  try { cache = await caches.open("vax-extract-v1"); const hit = await cache.match(url); if (hit) return new Uint8Array(await hit.arrayBuffer()); } catch { cache = null; }
  const r = await fetch(url, { mode: "cors" });
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const buf = new Uint8Array(await r.arrayBuffer());
  try { await cache?.put(url, new Response(buf)); } catch { /* storage full or blocked: fine */ }
  return buf;
}

/** File -> RGBA pixels, EXIF orientation applied (as the server's ImageOps.exif_transpose). */
async function decodeImage(file) {
  const bmp = await createImageBitmap(file, { imageOrientation: "from-image", colorSpaceConversion: "none", premultiplyAlpha: "none" });
  try {
    const c = new OffscreenCanvas(bmp.width, bmp.height), g = c.getContext("2d", { willReadFrequently: true });
    g.drawImage(bmp, 0, 0);
    const d = g.getImageData(0, 0, bmp.width, bmp.height);
    return { data: d.data, width: d.width, height: d.height, channels: 4 };
  } finally { bmp.close(); }
}

/**
 * @param {object} [opts]
 * @param {string} [opts.api=""]        base URL of the vaxextract server ("" = same origin)
 * @param {string} [opts.assets]        where vax-extract.js, vendor/ and models/ are served (default: next to this module)
 * @param {"auto"|"off"} [opts.device="auto"]  "off" always uploads the file
 * @param {"wasm"|"webgpu"} [opts.ep="wasm"]
 * @param {number} [opts.threads]       WASM threads (default: CPU cores, at most 4)
 * @param {(stage: string) => void} [opts.onStage]  "loading" | "reading" | "extracting" | "uploading"
 */
export function createExtractor(opts = {}) {
  const api = (opts.api ?? "").replace(/\/$/, "");
  const assets = (opts.assets ?? HERE).replace(/\/?$/, "/");
  const stage = (s) => { try { opts.onStage?.(s); } catch { /* the UI's problem */ } };
  let engine = null;

  const supported = () => opts.device !== "off" && typeof WebAssembly === "object" && typeof OffscreenCanvas === "function"
    && typeof createImageBitmap === "function";

  /** Loads OpenCV, ONNX Runtime, PDFium and the OCR models once; later calls share it. */
  function warmUp() {
    engine ??= (async () => {
      const t0 = performance.now();
      const [ort, { init: initPdfium }] = await Promise.all([
        import(/* @vite-ignore */ /* webpackIgnore: true */ assets + "vendor/ort.webgpu.min.mjs"),
        import(/* @vite-ignore */ /* webpackIgnore: true */ assets + "vendor/pdfium.js"),
        loadScript(assets + "vendor/opencv.js"), loadScript(assets + "vendor/clipper.js"),
      ]);
      ort.env.wasm.wasmPaths = assets + "vendor/";
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, opts.threads || Math.min(navigator.hardwareConcurrency || 4, 4)) : 1;
      if (globalThis.cv instanceof Promise) globalThis.cv = await globalThis.cv;
      if (!globalThis.cv?.Mat) await new Promise((r) => { globalThis.cv.onRuntimeInitialized = r; });
      const [det, rec, keys, pdfium] = await Promise.all([
        fetchCached(assets + "models/det.onnx"), fetchCached(assets + "models/rec.onnx"),
        fetch(assets + "models/rec_keys.json", { mode: "cors" }).then((r) => r.json()),
        initPdfium({ locateFile: (f) => assets + "vendor/" + f }),
      ]);
      const ep = opts.ep === "webgpu" && navigator.gpu ? "webgpu" : "wasm";
      const ocr = await createOcr({ ort, cv: globalThis.cv, Clipper: globalThis.ClipperLib, det, rec, keys, executionProviders: [ep] });
      const pdf = createPdfReader({ pdfium, ocr });
      const name = `ocr.js/${ep}${ep === "wasm" ? "-" + ort.env.wasm.numThreads + "t" : ""}`;
      return { ocr, pdf, name, loadSeconds: (performance.now() - t0) / 1000 };
    })();
    engine.catch(() => { engine = null; }); // a failed load is retried on the next file
    return engine;
  }

  /** The file read on this device: a document of docs/TOKEN_SPEC.md (words + boxes, no pixels). */
  async function readOnDevice(file) {
    const e = await warmUp();
    stage("reading");
    const t0 = performance.now();
    if (/\.pdf$/i.test(file.name) || file.type === "application/pdf") {
      const { times: _t, ...doc } = await e.pdf.readPdf(new Uint8Array(await file.arrayBuffer()));
      return { ...doc, engine: e.name + "+pdfium" };
    }
    const { times: _t, ...page } = await e.ocr.readPage(await decodeImage(file));
    return { version: 1, kind: "image", engine: e.name, ocrSeconds: +((performance.now() - t0) / 1000).toFixed(3), pages: [page] };
  }

  async function post(path, init) {
    const r = await fetch(api + path, { method: "POST", mode: "cors", ...init });
    const body = await r.json().catch(() => ({}));
    return { ok: r.ok, status: r.status, body };
  }

  async function upload(file, targets, full, signal) {
    stage("uploading");
    const fd = new FormData();
    fd.append("file", file);
    fd.append("targets", targets.join(";"));
    fd.append("full", String(full));
    const r = await post("/api/extract", { body: fd, signal });
    if (!r.ok) throw Object.assign(new Error(r.body.detail || `The server answered ${r.status}.`), { status: r.status });
    return r.body;
  }

  /**
   * @param {File|Blob & {name?: string}} file
   * @param {{targets?: string[], full?: boolean, signal?: AbortSignal}} [o]
   * @returns {Promise<{result: object, via: "device"|"upload", readSeconds?: number, fallback?: string}>}
   */
  async function extract(file, { targets = [], full = false, signal } = {}) {
    const name = file.name || "";
    const canDevice = supported() && (/\.pdf$/i.test(name) || file.type === "application/pdf" || DEVICE_IMAGES.test(name) || IMAGE_TYPES.test(file.type));
    if (!canDevice) return { result: await upload(file, targets, full, signal), via: "upload", fallback: "not readable on this device" };
    let doc;
    try {
      if (!engine) stage("loading");
      doc = await readOnDevice(file);
    } catch (err) {
      console.warn("vax-extract: device reading failed, uploading instead", err);
      return { result: await upload(file, targets, full, signal), via: "upload", fallback: `device: ${err.message || err}` };
    }
    stage("extracting");
    const r = await post("/api/extract-tokens", {
      headers: { "Content-Type": "application/json" }, signal,
      body: JSON.stringify({ document: doc, targets, full, fileName: name || null }),
    });
    if (r.ok) return { result: r.body, via: "device", readSeconds: doc.ocrSeconds };
    if (r.status === 422) { // the server wants pages read again (a bad text layer, a turned page): let it read the file
      return { result: await upload(file, targets, full, signal), via: "upload", fallback: "server asked for another reading" };
    }
    throw Object.assign(new Error(r.body.detail?.error || r.body.detail || `The server answered ${r.status}.`), { status: r.status });
  }

  return { extract, warmUp, readOnDevice, supported };
}
