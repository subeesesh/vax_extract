"""Download the browser OCR bench's libraries into device/web/vendor (git-ignored, ~38 MB).

    python tools/fetch_web_deps.py

Served from our own origin rather than a CDN: the bench is cross-origin isolated (needed for multi-threaded
WASM) and ONNX Runtime starts its worker threads from these files.
"""
from __future__ import annotations

import sys
from pathlib import Path

import httpx

VENDOR = Path(__file__).resolve().parents[1] / "device" / "web" / "vendor"
ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/"
PDFIUM = "https://cdn.jsdelivr.net/npm/@embedpdf/pdfium@2.15.1/dist/"
FILES = {
    "ort.webgpu.min.mjs": ORT + "ort.webgpu.min.mjs",  # WebGPU + WASM execution providers
    "ort-wasm-simd-threaded.jsep.mjs": ORT + "ort-wasm-simd-threaded.jsep.mjs",
    "ort-wasm-simd-threaded.jsep.wasm": ORT + "ort-wasm-simd-threaded.jsep.wasm",
    "opencv.js": "https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.10.0-release.1/dist/opencv.js",
    "clipper.js": "https://cdn.jsdelivr.net/npm/clipper-lib@6.4.2/clipper.js",
    # PDFium (BSD/Apache, packaged MIT): PDF text layers and page rendering, the engine the server uses too
    "pdfium.js": PDFIUM + "index.browser.js",
    "pdfium.wasm": PDFIUM + "pdfium.wasm",
}


def main() -> int:
    VENDOR.mkdir(parents=True, exist_ok=True)
    (VENDOR / ".gitignore").write_text("*\n", encoding="utf-8")
    with httpx.Client(follow_redirects=True, timeout=120) as c:
        for name, url in FILES.items():
            dest = VENDOR / name
            if dest.exists() and dest.stat().st_size > 0:
                print(f"{name}: present")
                continue
            r = c.get(url)
            if r.status_code != 200:
                print(f"{name}: HTTP {r.status_code} from {url}", file=sys.stderr)
                return 1
            dest.write_bytes(r.content)
            print(f"{name}: {len(r.content) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
