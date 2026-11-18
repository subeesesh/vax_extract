# Device token spec (version 1)

**Why:** to run the expensive part of extraction on the user's own hardware instead of our servers. OCR is
almost all of the server's CPU time (about 4 s per photographed page, while layout and rules take about 2 ms),
so the apps (Flutter) and websites (React, Angular) do the OCR on the phone's CPU/NPU or the browser's
WebGPU/WASM. They send only the words and their boxes. The Python service turns the tokens into the same
internal document its own reader builds, then runs layout, the Bedrock call and the rules (milliseconds of
CPU, then waiting on Bedrock). The result is the same final JSON as `POST /api/extract`.

```
device: file -> (PDF text layer | OCR) -> tokens JSON --POST /api/extract-tokens--> server: layout -> LLM -> rules -> JSON
fallback (weak device, see below):  file --POST /api/extract--> server: OCR -> layout -> LLM -> rules -> JSON
```

The extraction logic exists in one place only (`vaxextract/`). Device code only reads pixels and PDF text.
The file not leaving the device is a side effect, not a requirement: the fallback uploads it.

## Request

`POST /api/extract-tokens`, `Content-Type: application/json`

```json
{
  "targets": ["Rabies", "DHLPP / FVRCP", "Bordetella"],
  "full": false,
  "fileName": "luna-vaccines.pdf",
  "document": {
    "version": 1,
    "kind": "pdf",
    "engine": "rapidocr-dart/PP-OCRv6-small",
    "ocrSeconds": 1.84,
    "pages": [
      {
        "source": "text_layer",
        "width": 612, "height": 792,
        "tokens": [
          {"text": "LEPTO", "box": [72.0, 140.2, 101.5, 150.1], "line": 12, "style": [9.0, 0]},
          {"text": "(1",    "box": [104.0, 140.2, 113.0, 150.1], "line": 12, "style": [9.0, 0]},
          {"text": "YR)",   "box": [72.5, 151.0, 90.0, 160.9],  "line": 13, "style": [9.0, 0]}
        ]
      },
      {
        "source": "ocr",
        "tokens": [
          {"text": "RABIES 3YR", "poly": [[51,410],[248,404],[249,431],[52,437]], "conf": 0.97}
        ]
      }
    ]
  }
}
```

| Field | Meaning |
|---|---|
| `targets` | The requested vaccine names (per request). Empty means extraction only, with no mapping. |
| `full` | `true` returns the whole result (meta, layout text, history) with the final JSON under `output`. |
| `fileName` | Used only for the sheet record. |
| `document.version` | Always `1`. The server rejects versions it doesn't speak. |
| `document.kind` | `"pdf"` or `"image"`. |
| `document.engine` | Free text naming the OCR port and models, for traceability. |
| `document.ocrSeconds` | Time the device spent reading the file. Reported back in `meta.ocrSeconds`. |
| `pages[]` | 1 to 50 pages, in document order. |
| `pages[].source` | `"text_layer"` (words from the PDF) or `"ocr"`. |
| `pages[].width/height` | Optional, for information only. |
| `tokens[]` | Up to 5000 per page, **in reading order** as the engine gives them. |

### Token
| Field | When | Meaning |
|---|---|---|
| `text` | always | The recognised text: an OCR line or a single PDF word. |
| `poly` | OCR | The 4 box corners `[x, y]`, clockwise from top-left, exactly as the detector returns them. The server computes text tilt from the top edge, so send the real corners, not an axis-aligned box. |
| `box` | text layer | `[x0, y0, x1, y1]`. Give exactly one of `poly` and `box`. |
| `slope` | optional, with `box` | dy/dx of the top edge, if known. |
| `conf` | OCR | Recogniser score from 0 to 1. Default 1. |
| `line` | text layer | Index of the PDF text line the word belongs to. Number lines in content order, so line `n+1` is the line that follows line `n`. The server uses it to rejoin a cell wrapped inside a parenthesis (`LEPTO (1` / `YR)`). |
| `style` | text layer, optional | `[font size, colour as 0xRRGGBB integer]`. A word that differs from its neighbour in **both** size and colour is split into its own field (a red "Historical" badge next to a vaccine name). Omit it if the PDF library can't give colour; you lose only that split. |

Coordinates can use any unit (pixels, PDF points), but they must be consistent within a page, with y increasing
downwards. The layout only uses relative sizes.

## Responses
- **200**: the final JSON (identical to `/api/extract`), or the full result with `full: true`.
- **422 `{"detail": {"error": ..., "retry": [{"page": 0, "reason": "ocr_required" | "rotate"}]}}`**: some pages
  must be read again. Fix the pages listed (see the device rules below) and send the request again:
  - `ocr_required`: the page's text layer is garbled (letter-shifted font). Render that page and OCR it.
  - `rotate`: the OCR page was read sideways. Rotate the image 90 degrees both ways, OCR each, and keep the
    reading with the highest sum of `conf × characters`.
- **422** (other detail): the JSON doesn't match this spec (missing geometry, bad version, no pages).
- **502**: the LLM call failed. You can retry.

## Device rules (what the server's own reader does, which each port must match)

These rules cover reading only. Anything about meaning (dates, vaccines, rules) stays on the server.

### 1. PDF: text layer first
For each page, up to 50 pages:
1. Extract words with boxes (Flutter: `pdfrx`; web: `pdf.js` `getTextContent`, where items are split into
   words on spaces). Number the lines (`line`).
2. Use the text layer when it has **at least 15 words**, and the PDF doesn't draw most of its text in an
   invisible render mode (render mode 3, i.e. a scanner's OCR layer laid over an image). Otherwise go to 2.
3. The server also checks for garbled (letter-shifted) text and answers `ocr_required` for that page.

### 2. OCR pages (images, or PDF pages without a usable text layer)
- At most **10 OCR pages** per document. PDF pages are rendered at **200 dpi**.
- Images: apply EXIF orientation first. Multi-frame images (TIFF) count each frame as a page.
- **Preprocessing** (`vaxextract/preprocess.py`). Port it exactly:
  1. Downscale so the longest side is at most **2400 px** (area interpolation).
  2. Convert to grayscale.
  3. Normalise illumination: `background = GaussianBlur(dilate(gray, 15×15 ones), sigma=25)`, then
     `gray = gray / background × 255`.
  4. Deskew: projection-profile search from −10° to +10° in steps of 0.5°, on a copy downscaled to 800 px with an
     Otsu threshold. Score = sum of squared differences of the row sums. Rotate only if |angle| ≥ 0.3°
     (cubic interpolation, white border).
  5. Pass the result to OCR as a 3-channel image (gray copied into each channel).
- **OCR engine**: the same models as the server. **PP-OCRv6 small** detector and recogniser (`PP-OCRv6_det_small.onnx`,
  `PP-OCRv6_rec_small.onnx`, from RapidOCR 3.10.0), with no angle classifier. Settings:
  - Detector input: long side limited to **960 px**. For pages taller than **1.6 × their width** (phone
    screenshots), use **1440 px**.
  - Normalisation: mean 0.5, std 0.5. DB post-processing: thresh 0.3, box_thresh 0.5, unclip_ratio 1.6,
    dilation on, score mode "fast", max 1000 candidates.
  - Recogniser input height 48. Drop results with score < 0.5.
- **Sideways pages**: if at least half of the boxes with 4+ characters (and at least 5 of them) are more than
  1.5 × taller than they are wide, the page was photographed turned. Do the `rotate` retry above yourself
  before sending. The server checks the same thing and answers 422 if it was missed.

## Fallback: when the device should upload the file instead
Device OCR is the default. The server path (`POST /api/extract`, multipart file upload) stays available and
gives the same answer, so a client falls back to it when on-device reading would be too slow or can't run:

1. **Capability check at start-up**:
   - **Web:** fall back if neither WebGPU nor WebAssembly SIMD is available, or if the page is not
     cross-origin isolated. Without isolation WASM gets a single thread.
   - **Apps:** fall back if the ONNX Runtime session fails to load.
2. **Budget:** if the device's first OCR page takes longer than **8 s** (a starting value; set it from the
   bench numbers), send the rest of this document and
   later documents in the session to the server. Remember the decision per device (local storage), and
   re-test after an app update.
3. **Errors:** any exception while reading (out of memory, model download failed) means retrying that
   document through the upload path. Never show the user an OCR error.
4. **Files the port doesn't handle** (multi-frame TIFF in browsers, for example) go through the upload path.

Clients should report which path was used (e.g. `engine: "server-fallback"` in their own analytics), so we can
see how much OCR still lands on the server.

## Notes from the browser port (`device/web/ocr.js`)
The browser port reproduces the server's tokens exactly (identical layout text) on the test images checked
with `tools/web_ocr_check.mjs`. What it took, for whoever writes the Flutter port:
- **Float32 maths where numpy uses float32.** That means box scaling and mapping boxes back to the page,
  including rounding the resize ratio itself to float32. A 1e-6 difference in a box's tilt was enough to
  move a cell to another row.
- **Round half to even** wherever Python uses `round()` or `np.round` (resizing to multiples of 32, box
  scaling). Clipper offset input is truncated to integers, as pyclipper does.
- **Gaussian blur, bit-exact.** OpenCV blurs 8-bit images in fixed point. The kernel is integers summing to
  256 (error-diffused rounding), then an integer row pass, an integer column pass and `(sum + 32768) >> 16`.
  A float blur differs by 1 grey level on about 0.7 % of pixels. `ocr.js` has an exact, fast version.
  OpenCV.js's own blur is exact but takes about 6 s per page.
- **Download size (web):** models 31 MB (detector 10 MB, recogniser 21 MB), ONNX Runtime WebGPU build
  22 MB of WASM, OpenCV.js 10 MB. Serve them with long cache lifetimes, so it's a one-time cost per browser.
  A smaller English-only recogniser would cut the models a lot, but it is a different model, so the server
  must switch with it, and accuracy would need re-checking.
- **Web headers:** multi-threaded WASM needs `Cross-Origin-Opener-Policy: same-origin` and
  `Cross-Origin-Embedder-Policy: require-corp`, plus HTTPS (or localhost). Serve ONNX Runtime's files from
  your own origin.
- **CSP:** `ocr.js` generates the blur's inner loop with `new Function`. A site with a strict Content Security
  Policy (no `unsafe-eval`) needs that loop written out instead.

## Notes from the Flutter port (`device/app`)
Identical layout text to the server on the same 40 test images (checked with the headless Windows app in
`device/app/example`, about 2.6 s per page on a laptop CPU). It uses `flutter_onnxruntime` and `opencv_dart`
(whose native `gaussianBlur` is already exact) plus a small Dart port of Clipper's offset. `opencv_dart` compiles
OpenCV from source on first build. On machines with 16 GB RAM or less, set `parallel_jobs: 2` under
`hooks.user_defines.dartcv4` in the app's `pubspec.yaml`, or the compiler runs out of memory.

## Checking a port
1. `python tools/device_tokens.py dump <test folder> --out device_ref` writes the server's own reading of
   every file in this format (`<file>.tokens.json`), plus the layout text the LLM sees (`<file>.layout.txt`).
2. The port reads the same files and writes `device_out/<file>.tokens.json`.
3. `python tools/device_tokens.py compare device_ref device_out --show 10` prints a per-file similarity of
   the layout text, plus the lines that differ. Identical layout text means identical LLM input. Fix the port
   until the ratios are at or near 1.000 before spending anything on LLM runs.
4. To separate the port from the image decoder, feed the port the server's decoded pixels:
   `python tools/device_tokens.py pixels <folder> --out pixels` writes them as raw RGB.
   `tools/web_ocr_check.mjs` does this for the browser port in Node.

## Browser bench (speed on real devices)
1. `python tools/fetch_web_deps.py` (once; downloads ONNX Runtime Web, OpenCV.js and Clipper into
   `device/web/vendor`).
2. `python -m vaxextract.server`, then open `http://localhost:8000/ocr-bench`.
3. Pick WebGPU or WASM, load the models, choose images and run. The page shows per-stage medians and can
   download a tokens bundle (`compare device_ref bundle.json`) and a timings CSV.
4. Phones need HTTPS for WebGPU and threads. Use a tunnel (e.g. `cloudflared tunnel --url http://localhost:8000`)
   or uvicorn with a certificate.
