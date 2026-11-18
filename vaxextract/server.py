"""Web UI: upload a document, pick the requested vaccine names, get the extraction back.

    python -m vaxextract.server            # http://127.0.0.1:8000
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .llm import LlmError
from .pipeline import Config, extract_bytes, extract_document, load_dotenv, read_layout
from .sheet import update_sheet, verified_by
from .tokens import DocumentIn, problems, to_document

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 25 * 1024 * 1024
log = logging.getLogger(__name__)


load_dotenv(Path.cwd() / ".env")
app = FastAPI(title="vaxextract")
# Websites on other origins (the Angular apps) calling this server: VAX_CORS_ORIGINS="https://a.example,https://b.example"
_cors = [o.strip() for o in os.environ.get("VAX_CORS_ORIGINS", "").split(",") if o.strip()]
if _cors:
    from fastapi.middleware.cors import CORSMiddleware

    app.add_middleware(CORSMiddleware, allow_origins=_cors, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
_lock = threading.Lock()  # the OCR engine is a shared singleton


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/targets")
def targets():
    """Suggested names for the picker (VAX_TARGETS, ';'-separated); the user can add any others."""
    raw = os.environ.get("VAX_TARGETS", "Bordetella;Canine Influenza;DHLPP / FVRCP;Parvo;Rabies")
    return [t.strip() for t in raw.split(";") if t.strip()]


@app.post("/api/extract")
def extract(file: UploadFile = File(...), targets: str = Form(""), full: bool = Form(False)):
    """Returns the slim payload; `full=true` returns the whole Result (history, meta) for the UI, plus the slim
    payload under `output`."""
    names = [t.strip() for t in targets.split(";") if t.strip()]  # none -> extraction only, no mapping
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file larger than 25 MB")
    try:
        with _lock:
            cfg = Config.from_env()
            res = extract_bytes(data, cfg, targets=names)
            if os.environ.get("VAX_SHEET"):
                try:
                    update_sheet(os.environ["VAX_SHEET"], res, file.filename,
                                 verified_by(cfg.primary.model, cfg.ocr_engine))
                except Exception:  # the sheet is a side record; never fail the extraction over it
                    log.exception("sheet update failed")
    except LlmError as e:
        raise HTTPException(502, f"LLM error: {e}")
    except Exception as e:  # unreadable / unsupported file
        raise HTTPException(422, f"could not process {file.filename}: {e}")
    return {**res.model_dump(), "output": res.to_output()} if full else res.to_output()


class TokenRequest(BaseModel):
    document: DocumentIn
    targets: list[str] = []
    full: bool = False
    fileName: Optional[str] = None  # for the sheet record only


@app.post("/api/extract-tokens")
def extract_tokens(req: TokenRequest):
    """The device read the file (docs/TOKEN_SPEC.md) and sends words + boxes, never the file: same answer as
    /api/extract. 422 with `retry` lists pages the device must read again (OCR a bad text layer, rotate)."""
    retry = problems(req.document)
    if retry:
        raise HTTPException(422, {"error": "pages need another reading", "retry": retry})
    names = [t.strip() for t in req.targets if t.strip()]
    try:
        cfg = Config.from_env()
        res = extract_document(to_document(req.document), cfg, targets=names,
                               ocr_seconds=req.document.ocrSeconds or 0.0)
    except LlmError as e:
        raise HTTPException(502, f"LLM error: {e}")
    if os.environ.get("VAX_SHEET"):
        try:
            with _lock:
                update_sheet(os.environ["VAX_SHEET"], res, req.fileName or "(device upload)",
                             verified_by(cfg.primary.model, req.document.engine or "device"))
        except Exception:  # the sheet is a side record; never fail the extraction over it
            log.exception("sheet update failed")
    return {**res.model_dump(), "output": res.to_output()} if req.full else res.to_output()


@app.post("/api/layout")
def layout(file: UploadFile = File(...)):
    """OCR + layout only, no LLM call: the serialized text the LLM would receive."""
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file larger than 25 MB")
    t0 = time.time()
    try:
        with _lock:
            doc, text = read_layout(data, os.environ.get("VAX_OCR", "rapid"))
    except Exception as e:  # unreadable / unsupported file
        raise HTTPException(422, f"could not process {file.filename}: {e}")
    return {"text": text, "kind": doc.kind, "pages": len(doc.pages),
            "sources": [p.source for p in doc.pages], "duration": round(time.time() - t0, 3)}


# ---------- browser OCR bench (/ocr-bench): the server's OCR models run on the visitor's CPU / GPU ----------
BENCH = Path(__file__).resolve().parents[1] / "device" / "web"  # the on-device web extractor
BENCH_MODELS = {"det.onnx": "PP-OCRv6_det_small.onnx", "rec.onnx": "PP-OCRv6_rec_small.onnx"}  # = ocr.py's models


def _models_dir() -> Path:
    import rapidocr  # optional dependency ('rapid' extra), as for the server's own OCR

    return Path(rapidocr.__file__).parent / "models"


_KEYS: list[str] = []


def _rec_keys() -> list[str]:
    """The recogniser's characters, stored in the ONNX metadata (RapidOCR reads them the same way)."""
    if not _KEYS:
        import onnxruntime as ort

        s = ort.InferenceSession(str(_models_dir() / BENCH_MODELS["rec.onnx"]), providers=["CPUExecutionProvider"])
        _KEYS.extend(s.get_modelmeta().custom_metadata_map["character"].splitlines())
    return _KEYS


@app.middleware("http")
async def _isolate_bench(request, call_next):
    """Cross-origin isolation for the pages that read files on the device (the bench and the main page): without
    it browsers refuse SharedArrayBuffer and WASM runs on one thread. Everything they load is same-origin (vendor
    files, see tools/fetch_web_deps.py). The reader's files may also be loaded by other sites (the Angular apps)."""
    resp = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/ocr-bench"):
        resp.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        resp.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    if path.startswith("/ocr-bench/"):
        resp.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
    return resp


@app.get("/ocr-bench")
def bench_index():
    return FileResponse(BENCH / "index.html")


@app.get("/ocr-bench/models/rec_keys.json")
def bench_keys():
    return _rec_keys()


@app.get("/ocr-bench/models/{name}")
def bench_model(name: str):
    if name not in BENCH_MODELS:
        raise HTTPException(404)
    return FileResponse(_models_dir() / BENCH_MODELS[name], media_type="application/octet-stream",
                        headers={"Cache-Control": "public, max-age=86400"})


@app.get("/ocr-bench/{path:path}")
def bench_file(path: str):
    f = (BENCH / path).resolve()
    if not f.is_file() or not f.is_relative_to(BENCH.resolve()):
        raise HTTPException(404, "not found (vendor files: python tools/fetch_web_deps.py)")
    media = {".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm", ".ts": "text/plain"}.get(f.suffix)
    return FileResponse(f, media_type=media, headers={"Cache-Control": "public, max-age=86400"} if "vendor" in f.parts else None)


def main() -> None:
    import uvicorn
    uvicorn.run(app, host=os.environ.get("VAX_HOST", "127.0.0.1"), port=int(os.environ.get("VAX_PORT", "8000")))


if __name__ == "__main__":
    main()
