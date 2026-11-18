// Browser/Node port of the server's OCR reading of one image page, step for step:
//   vaxextract/preprocess.py (downscale, illumination, deskew)  ->  vaxextract/ocr.py (detector size)
//   ->  RapidOCR 3.10 (PP-OCRv6 small det + rec, no angle classifier)  ->  vaxextract/ingest.py (sideways retry)
// Output: tokens in docs/TOKEN_SPEC.md format ({text, poly, conf}).
// Dependencies are injected so the same file runs in the bench page and in tools/web_ocr_check.mjs:
//   ort = onnxruntime-web, cv = OpenCV.js, Clipper = clipper-lib (the Clipper 6.4.2 that pyclipper wraps).
// Where numpy computes in float32 or rounds half to even, this file does the same: the layout regroups
// rows on sub-pixel box shifts, so "close" is not good enough.

const PRE_MAX_SIDE = 2400;                       // preprocess.py
const DET_LIMIT = 960, DET_LIMIT_TALL = 1440, TALL_RATIO = 1.6;   // ocr.py
const RAPID_MAX_SIDE = 2000, RAPID_MIN_SIDE = 30;                 // RapidOCR Global
const PAD_MIN_HEIGHT = 30, PAD_WH_RATIO = 8;
const THRESH = 0.3, BOX_THRESH = 0.5, UNCLIP_RATIO = 1.6, MAX_CANDIDATES = 1000, MIN_SIZE = 3;
const REC_H = 48, REC_W = 320, REC_BATCH = 6, TEXT_SCORE = 0.5;
const SORT_Y_THRESHOLD = 10;

const f32 = Math.fround;
const trunc = Math.trunc;
/** Python round() / np.round(): half to even. */
function roundEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : r;
}
const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

export async function createOcr({ ort, cv, Clipper, det, rec, keys, executionProviders = ["wasm"] }) {
  // det/rec: model bytes (Uint8Array) or URL; keys: the recogniser's character list (rec_keys.json)
  const opts = { executionProviders, graphOptimizationLevel: "all" };
  const detSession = await ort.InferenceSession.create(det, opts);
  const recSession = await ort.InferenceSession.create(rec, opts);
  const chars = ["blank", ...keys, " "];

  // ---------------------------------------------------------------- helpers
  const del = (...mats) => mats.forEach((m) => m && !m.isDeleted() && m.delete());

  function rot90(src, k) {           // np.rot90(img, k): counter-clockwise
    const t = new cv.Mat(), out = new cv.Mat();
    cv.transpose(src, t);
    cv.flip(t, out, k === 1 ? 0 : 1);
    t.delete();
    return out;
  }

  function resize(src, w, h, interp = cv.INTER_LINEAR) {
    const out = new cv.Mat();
    cv.resize(src, out, new cv.Size(w, h), 0, 0, interp);
    return out;
  }

  // ---------------------------------------------------------------- preprocess.py
  /** cv2.GaussianBlur(gray8, (0, 0), sigma), bit-exact. OpenCV blurs 8-bit images in fixed point: a kernel of
   *  integers summing to 256 (error-diffused rounding), an integer row pass, an integer column pass, then
   *  (sum + 2^15) >> 16. For sigma 25 the kernel holds only 0..4, so it is a sum of ~32 box filters, each O(1)
   *  per pixel with prefix sums. OpenCV.js's own GaussianBlur gives the same pixels ~30x slower (5.9 s on a
   *  2400 px page: no SIMD path in the WASM build). Checked against cv2 on real pages: 0 differing pixels. */
  function gaussianBlurExact(src, sigma) {
    const n = Math.round(sigma * 3 * 2 + 1) | 1, n2 = (n - 1) >> 1, scale2 = -0.125 / (sigma * sigma);
    const vals = [];
    let sum = 0;
    for (let i = 0, x = 1 - n; i < n2; i++, x += 2) { const t = Math.exp(x * x * scale2); vals.push(t); sum += t; }
    const mul1 = 1 / (sum * 2 + 1), k = new Array(n).fill(0);
    let err = 0, tot = 0;
    for (let i = 0; i < n2; i++) {
      const adj = vals[i] * mul1 * 256 + err, v = roundEven(adj);
      err = adj - v;
      k[i] = k[n - 1 - i] = v;
      tot += v;
    }
    k[n2] = 256 - 2 * tot;
    // sum_i k[i] * p[x + i] = sum_j c[j] * P[x + j], P = prefix sums: +1 at run end + 1, -1 at run start
    const c = new Map();
    for (let v = 1, kmax = Math.max(...k); v <= kmax; v++) {
      for (let i = 0; i < n; i++) {
        if (k[i] < v) continue;
        let j = i;
        while (j + 1 < n && k[j + 1] >= v) j++;
        c.set(j + 1, (c.get(j + 1) || 0) + 1);
        c.set(i, (c.get(i) || 0) - 1);
        i = j;
      }
    }
    const taps = [...c].filter(([, w]) => w !== 0).sort((a, b) => a[0] - b[0]);
    // the taps as straight-line code (64 terms of weight +-1 for sigma 25): ~4x faster than a loop over them
    const expr = taps.map(([o, wt]) => `${wt < 0 ? "-" : "+"}${Math.abs(wt) === 1 ? "" : Math.abs(wt) + "*"}L[i+${o}]`).join("");
    const tapsAt = new Function("L", "i", `return ${expr};`);
    const reflect = (i, len) => {        // BORDER_REFLECT_101
      if (len === 1) return 0;
      while (i < 0 || i >= len) i = i < 0 ? -i : 2 * (len - 1) - i;
      return i;
    };
    const h = src.rows, w = src.cols, px = src.data;
    const idxW = Int32Array.from({ length: w + 2 * n2 }, (_, i) => reflect(i - n2, w));
    const idxH = Int32Array.from({ length: h + 2 * n2 }, (_, i) => reflect(i - n2, h));
    const line = new Int32Array(Math.max(w, h) + 2 * n2 + 1);
    const colsT = new Int32Array(w * h);  // row pass result, transposed so the column pass reads contiguously
    for (let y = 0, o = 0; y < h; y++, o += w) {
      for (let i = 0, L = w + 2 * n2; i < L; i++) line[i + 1] = line[i] + px[o + idxW[i]];
      for (let x = 0; x < w; x++) colsT[x * h + y] = tapsAt(line, x);
    }
    const out = new cv.Mat(h, w, cv.CV_8U), od = out.data;
    for (let x = 0, o = 0; x < w; x++, o += h) {
      for (let i = 0, L = h + 2 * n2; i < L; i++) line[i + 1] = line[i] + colsT[o + idxH[i]];
      for (let y = 0; y < h; y++) {
        const v = (tapsAt(line, y) + 32768) >> 16;
        od[y * w + x] = v > 255 ? 255 : v;
      }
    }
    return out;
  }

  function estimateSkew(gray) {
    const h = gray.rows, w = gray.cols, s = 800 / Math.max(h, w);
    const small = s < 1 ? resize(gray, Math.max(1, trunc(w * s)), Math.max(1, trunc(h * s)), cv.INTER_AREA) : gray;
    const bw = new cv.Mat();
    cv.threshold(small, bw, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU);
    if (small !== gray) small.delete();
    if (cv.countNonZero(bw) < 200) { bw.delete(); return 0; }
    const sh = bw.rows, sw = bw.cols, centre = new cv.Point(sw / 2, sh / 2), rot = new cv.Mat();
    let best = 0, bestScore = -1;
    for (let i = 0; i < 41; i++) {     // np.arange(-10, 10 + 1e-6, 0.5)
      const a = -10 + i * 0.5;
      const m = cv.getRotationMatrix2D(centre, a, 1.0);
      cv.warpAffine(bw, rot, m, new cv.Size(sw, sh), cv.INTER_NEAREST);
      m.delete();
      const d = rot.data;
      let prev = -1, score = 0;
      for (let y = 0; y < sh; y++) {
        let sum = 0;
        for (let x = 0, o = y * sw; x < sw; x++) sum += d[o + x];
        if (y > 0) score += (sum - prev) * (sum - prev);
        prev = sum;
      }
      if (score > bestScore) { best = a; bestScore = score; }
    }
    del(bw, rot);
    return best;
  }

  function preprocess(src) {          // RGB(A) Mat -> cleaned gray Mat
    const h = src.rows, w = src.cols, scale = PRE_MAX_SIDE / Math.max(h, w);
    const small = scale < 1 ? resize(src, trunc(w * scale), trunc(h * scale), cv.INTER_AREA) : src;
    const gray = new cv.Mat();
    cv.cvtColor(small, gray, small.channels() === 4 ? cv.COLOR_RGBA2GRAY : cv.COLOR_RGB2GRAY);
    if (small !== src) small.delete();
    // normalize_illumination
    const k = cv.Mat.ones(15, 15, cv.CV_8U), dil = new cv.Mat(), norm = new cv.Mat();
    cv.dilate(gray, dil, k);
    const bg = gaussianBlurExact(dil, 25);
    cv.divide(gray, bg, norm, 255);
    del(k, dil, bg, gray);
    // deskew
    const a = estimateSkew(norm);
    if (Math.abs(a) < 0.3) return norm;
    const m = cv.getRotationMatrix2D(new cv.Point(norm.cols / 2, norm.rows / 2), a, 1.0), out = new cv.Mat();
    cv.warpAffine(norm, out, m, new cv.Size(norm.cols, norm.rows), cv.INTER_CUBIC, cv.BORDER_CONSTANT,
                  new cv.Scalar(255, 255, 255, 255));
    del(m, norm);
    return out;
  }

  // ---------------------------------------------------------------- RapidOCR detector
  function resizeToMultiple32(img, ratio) {  // reduce_max_side / increase_min_side / DetPreProcess.resize
    const h = img.rows, w = img.cols;
    const rh = trunc(roundEven(trunc(h * ratio) / 32) * 32), rw = trunc(roundEven(trunc(w * ratio) / 32) * 32);
    if (rh <= 0 || rw <= 0) return null;
    return { img: resize(img, rw, rh), rh, rw };
  }

  function miniBox(pointsMat) {
    const rect = cv.minAreaRect(pointsMat);
    const p = cv.RotatedRect.points(rect).map((q) => [f32(q.x), f32(q.y)]);
    p.sort((a, b) => a[0] - b[0]);
    const [i1, i4] = p[1][1] > p[0][1] ? [0, 1] : [1, 0];
    const [i2, i3] = p[3][1] > p[2][1] ? [2, 3] : [3, 2];
    return { box: [p[i1], p[i2], p[i3], p[i4]], sside: Math.min(rect.size.width, rect.size.height) };
  }

  function boxScoreFast(pred, box) {
    const h = pred.rows, w = pred.cols, clip = (v, hi) => Math.min(Math.max(v, 0), hi);
    const xs = box.map((p) => p[0]), ys = box.map((p) => p[1]);
    const xmin = clip(Math.floor(Math.min(...xs)), w - 1), xmax = clip(Math.ceil(Math.max(...xs)), w - 1);
    const ymin = clip(Math.floor(Math.min(...ys)), h - 1), ymax = clip(Math.ceil(Math.max(...ys)), h - 1);
    const mask = cv.Mat.zeros(ymax - ymin + 1, xmax - xmin + 1, cv.CV_8U);
    const poly = cv.matFromArray(4, 1, cv.CV_32SC2, box.flatMap((p) => [trunc(f32(p[0] - xmin)), trunc(f32(p[1] - ymin))]));
    const polys = new cv.MatVector();
    polys.push_back(poly);
    cv.fillPoly(mask, polys, new cv.Scalar(1));
    const roi = pred.roi(new cv.Rect(xmin, ymin, xmax - xmin + 1, ymax - ymin + 1));
    const score = cv.mean(roi, mask)[0];
    del(mask, poly, roi);
    polys.delete();
    return score;
  }

  function unclip(box) {
    let area = 0, length = 0;          // shapely Polygon(box).area / .length
    for (let i = 0; i < 4; i++) {
      const [x0, y0] = box[i], [x1, y1] = box[(i + 1) % 4];
      area += x0 * y1 - x1 * y0;
      length += Math.hypot(x1 - x0, y1 - y0);
    }
    const distance = (Math.abs(area) / 2) * UNCLIP_RATIO / length;
    const co = new Clipper.ClipperOffset();   // pyclipper: float coordinates truncate to integers
    co.AddPath(box.map(([x, y]) => ({ X: trunc(x), Y: trunc(y) })), Clipper.JoinType.jtRound, Clipper.EndType.etClosedPolygon);
    const out = new Clipper.Paths();
    co.Execute(out, distance);
    return out.flat().flatMap((p) => [p.X, p.Y]);
  }

  function orderClockwise(pts) {     // order_points_clockwise + clip_det_res
    const xs = pts.map((p, i) => [p, i]).sort((a, b) => a[0][0] - b[0][0] || a[1] - b[1]).map((x) => x[0]);
    const left = [xs[0], xs[1]].sort((a, b) => a[1] - b[1]), right = [xs[2], xs[3]].sort((a, b) => a[1] - b[1]);
    return [left[0], right[0], right[1], left[1]];
  }

  async function detect(img) {        // img: gray Mat (after RapidOCR resize + padding)
    const h = img.rows, w = img.cols, limit = detLimit;
    const ratio = Math.max(h, w) > limit ? limit / (h > w ? h : w) : 1.0;
    const r = resizeToMultiple32(img, ratio);
    if (!r) return [];
    const n = r.rh * r.rw, data = new Float32Array(3 * n), px = r.img.data;
    for (let i = 0; i < n; i++) data[i] = data[n + i] = data[2 * n + i] = f32((px[i] / 255 - 0.5) / 0.5);
    r.img.delete();
    const out = await detSession.run({ [detSession.inputNames[0]]: new ort.Tensor("float32", data, [1, 3, r.rh, r.rw]) });
    const t = out[detSession.outputNames[0]], H = t.dims[2], W = t.dims[3], prob = t.data;

    const pred = cv.matFromArray(H, W, cv.CV_32F, prob);
    const seg = new cv.Mat(H, W, cv.CV_8U);
    for (let i = 0; i < H * W; i++) seg.data[i] = prob[i] > THRESH ? 1 : 0;
    const k = cv.Mat.ones(2, 2, cv.CV_8U), mask = new cv.Mat();
    cv.dilate(seg, mask, k);
    for (let i = 0; i < H * W; i++) mask.data[i] *= 255;
    const contours = new cv.MatVector(), hier = new cv.Mat();
    cv.findContours(mask, contours, hier, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);
    del(seg, k, mask, hier);

    const boxes = [];
    for (let c = 0, nc = Math.min(contours.size(), MAX_CANDIDATES); c < nc; c++) {
      const contour = contours.get(c);
      const { box, sside } = miniBox(contour);
      contour.delete();
      if (sside < MIN_SIZE) continue;
      if (BOX_THRESH > boxScoreFast(pred, box)) continue;
      const exp = unclip(box);
      if (exp.length < 6) continue;
      const em = cv.matFromArray(exp.length / 2, 1, cv.CV_32SC2, exp);
      const mb = miniBox(em);
      em.delete();
      if (mb.sside < MIN_SIZE + 2) continue;
      const scaled = mb.box.map(([x, y]) => [
        Math.min(Math.max(roundEven(f32(f32(x / W) * w)), 0), w),
        Math.min(Math.max(roundEven(f32(f32(y / H) * h)), 0), h)]);
      // filter_det_res
      const b = orderClockwise(scaled).map(([x, y]) => [trunc(Math.min(Math.max(x, 0), w - 1)), trunc(Math.min(Math.max(y, 0), h - 1))]);
      const rw = trunc(Math.hypot(b[0][0] - b[1][0], b[0][1] - b[1][1])), rh = trunc(Math.hypot(b[0][0] - b[3][0], b[0][1] - b[3][1]));
      if (rw <= 3 || rh <= 3) continue;
      boxes.push(b);
    }
    del(pred);
    contours.delete();
    // TextDetector.sorted_boxes: stable by y of the first point, then lines (dy >= 10) left to right
    const byY = boxes.map((b, i) => [b, i]).sort((a, b) => a[0][0][1] - b[0][0][1] || a[1] - b[1]).map((x) => x[0]);
    let line = 0;
    const keyed = byY.map((b, i) => {
      if (i > 0 && b[0][1] - byY[i - 1][0][1] >= SORT_Y_THRESHOLD) line++;
      return [b, line, i];
    });
    keyed.sort((a, b) => a[1] - b[1] || a[0][0][0] - b[0][0][0] || a[2] - b[2]);
    return keyed.map((x) => x[0]);
  }

  // ---------------------------------------------------------------- RapidOCR recogniser
  function cropRotated(img, b) {     // get_rotate_crop_image
    const nrm = (p, q) => trunc(f32(Math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2)));
    const cw = Math.max(nrm(b[0], b[1]), nrm(b[2], b[3])), ch = Math.max(nrm(b[0], b[3]), nrm(b[1], b[2]));
    const src = cv.matFromArray(4, 1, cv.CV_32FC2, b.flat());
    const dst = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, cw, 0, cw, ch, 0, ch]);
    const M = cv.getPerspectiveTransform(src, dst), out = new cv.Mat();
    cv.warpPerspective(img, out, M, new cv.Size(cw, ch), cv.INTER_CUBIC, cv.BORDER_REPLICATE);
    del(src, dst, M);
    if (out.rows / out.cols >= 1.5) { const r = rot90(out, 1); out.delete(); return r; }
    return out;
  }

  async function recognize(crops) {
    const ratios = crops.map((m) => m.cols / m.rows);
    const order = ratios.map((r, i) => [r, i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((x) => x[1]);
    const res = new Array(crops.length);
    for (let beg = 0; beg < crops.length; beg += REC_BATCH) {
      const ids = order.slice(beg, beg + REC_BATCH);
      const maxWh = Math.max(REC_W / REC_H, ...ids.map((i) => ratios[i]));
      const imgW = trunc(REC_H * maxWh), plane = REC_H * imgW;
      const data = new Float32Array(ids.length * 3 * plane);   // zero = the normalised padding
      ids.forEach((id, bi) => {
        const m = crops[id], ratio = m.cols / m.rows;
        const rw = Math.ceil(REC_H * ratio) > imgW ? imgW : Math.ceil(REC_H * ratio);
        const r = resize(m, rw, REC_H), px = r.data, base = bi * 3 * plane;
        for (let y = 0; y < REC_H; y++) for (let x = 0; x < rw; x++) {
          const v = f32((px[y * rw + x] / 255 - 0.5) / 0.5), o = y * imgW + x;
          data[base + o] = data[base + plane + o] = data[base + 2 * plane + o] = v;
        }
        r.delete();
      });
      const out = await recSession.run({ [recSession.inputNames[0]]: new ort.Tensor("float32", data, [ids.length, 3, REC_H, imgW]) });
      const t = out[recSession.outputNames[0]], T = t.dims[1], C = t.dims[2], p = t.data;
      ids.forEach((id, bi) => {     // CTCLabelDecode, remove_duplicate=True, blank = 0
        let text = "", prev = -1;
        const confs = [];
        for (let s = 0; s < T; s++) {
          let best = 0, bp = -Infinity;
          for (let c = 0, o = (bi * T + s) * C; c < C; c++) if (p[o + c] > bp) { bp = p[o + c]; best = c; }
          if (best !== 0 && best !== prev) { text += chars[best]; confs.push(Math.round(bp * 1e5) / 1e5); }
          prev = best;
        }
        const mean = confs.length ? confs.reduce((a, b) => a + b, 0) / confs.length : 0;
        res[id] = [text, Math.round(mean * 1e5) / 1e5];
      });
    }
    return res;
  }

  // ---------------------------------------------------------------- one RapidOCR call (ocr.py RapidEngine.run)
  let detLimit = DET_LIMIT;
  async function rapid(gray, times) {
    const oriH = gray.rows, oriW = gray.cols;
    detLimit = oriH > TALL_RATIO * oriW ? DET_LIMIT_TALL : DET_LIMIT;
    // resize_image_within_bounds (the second step's ratios replace the first's, as in RapidOCR)
    let img = gray, ratioH = 1, ratioW = 1;
    if (Math.max(img.rows, img.cols) > RAPID_MAX_SIDE) {
      const h = img.rows, w = img.cols, r = resizeToMultiple32(img, RAPID_MAX_SIDE / (h > w ? h : w));
      img = r.img; ratioH = h / r.rh; ratioW = w / r.rw;
    }
    if (Math.min(img.rows, img.cols) < RAPID_MIN_SIDE) {
      const h = img.rows, w = img.cols, r = resizeToMultiple32(img, RAPID_MIN_SIDE / (h < w ? h : w));
      if (img !== gray) img.delete();
      img = r.img; ratioH = h / r.rh; ratioW = w / r.rw;
    }
    // apply_vertical_padding
    let top = 0;
    if (img.rows <= PAD_MIN_HEIGHT || img.cols / img.rows > PAD_WH_RATIO) {
      const newH = Math.max(trunc(img.cols / PAD_WH_RATIO), PAD_MIN_HEIGHT) * 2;
      top = trunc(Math.abs(newH - img.rows) / 2);
      const padded = new cv.Mat();
      cv.copyMakeBorder(img, padded, top, top, 0, 0, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0, 0));
      if (img !== gray) img.delete();
      img = padded;
    }
    let t = now();
    const boxes = await detect(img);
    times.det += now() - t;
    if (!boxes.length) { if (img !== gray) img.delete(); return []; }
    t = now();
    const crops = boxes.map((b) => cropRotated(img, b));
    if (img !== gray) img.delete();
    const texts = await recognize(crops);
    crops.forEach((m) => m.delete());
    times.rec += now() - t;
    const tokens = [];
    boxes.forEach((b, i) => {
      const [text, conf] = texts[i];
      if (!text.trim() || conf < TEXT_SCORE) return;
      const poly = b.map(([x, y]) => {      // map_boxes_to_original: float32 array op, the ratio rounds to float32 too
        const X = f32(x * f32(ratioW)), Y = f32(f32(y - top) * f32(ratioH));
        return [Math.min(Math.max(X, 0), oriW), Math.min(Math.max(Y, 0), oriH)];
      });
      tokens.push({ text, poly, conf });
    });
    return tokens;
  }

  // ---------------------------------------------------------------- ingest.py _ocr_once / _ocr_rgb
  async function ocrOnce(src, times) {
    let t = now();
    const gray = preprocess(src);
    times.pre += now() - t;
    const size = [gray.cols, gray.rows];
    try { return { tokens: await rapid(gray, times), size }; } finally { gray.delete(); }
  }

  const sideways = (tokens) => {
    const words = tokens.filter((tk) => tk.text.trim().length >= 4);
    const tall = words.filter((tk) => {
      const xs = tk.poly.map((p) => p[0]), ys = tk.poly.map((p) => p[1]);
      return Math.max(...ys) - Math.min(...ys) > 1.5 * (Math.max(...xs) - Math.min(...xs));
    }).length;
    return words.length >= 5 && tall >= 0.5 * words.length;
  };
  const quality = (tokens) => tokens.reduce((a, tk) => a + tk.conf * tk.text.trim().length, 0);

  /** pixels: {data: Uint8Array|Uint8ClampedArray, width, height, channels: 3|4} (ImageData has channels 4) */
  async function readPage(pixels) {
    const times = { pre: 0, det: 0, rec: 0, total: 0, rotated: false };
    const t0 = now();
    const src = new cv.Mat(pixels.height, pixels.width, pixels.channels === 3 ? cv.CV_8UC3 : cv.CV_8UC4);
    src.data.set(pixels.data);
    try {
      let best = await ocrOnce(src, times);
      if (sideways(best.tokens)) {   // read it turned both ways; keep the reading the recogniser is surest of
        times.rotated = true;
        for (const k of [1, 3]) {
          const turned = rot90(src, k);
          const r = await ocrOnce(turned, times);
          turned.delete();
          if (quality(r.tokens) > quality(best.tokens)) best = r;
        }
      }
      times.total = now() - t0;
      return { source: "ocr", width: best.size[0], height: best.size[1], tokens: best.tokens, times };
    } finally { src.delete(); }
  }

  return { readPage, release: async () => { await detSession.release(); await recSession.release(); } };
}
