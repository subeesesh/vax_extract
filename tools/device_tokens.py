"""Reference tokens for device OCR ports, and the check that a port reads documents like the server does.

    python tools/device_tokens.py dump complete_test_doc --out device_ref
        server reading of every file -> device_ref/<name>.tokens.json (TOKEN_SPEC format) + <name>.layout.txt

    python tools/device_tokens.py compare device_ref device_out
        device_out/<name>.tokens.json (written by the Flutter / web port), or one bundle .json downloaded from
        the browser bench (/ocr-bench) -> layout text, compared with the reference layout text per file:
        similarity ratio, token counts, and the lines only one side has

    python tools/device_tokens.py pixels complete_test_doc --out pixels
        decoded RGB frames + recogniser characters for tools/web_ocr_check.mjs (the JS port on identical pixels)

Layout text is what the LLM reads, so equal layout text means an equal answer; a low ratio points at the OCR
port (preprocessing, detector size, box post-processing) before any LLM money is spent.
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
import time
from pathlib import Path

from vaxextract.cli import EXTS
from vaxextract.layout import serialize
from vaxextract.pipeline import read_layout
from vaxextract.tokens import DocumentIn, from_document, problems, to_document


def dump(src: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in src.rglob("*") if f.suffix.lower() in EXTS) if src.is_dir() else [src]
    rc = 0
    for f in files:
        t0 = time.time()
        try:
            doc, text = read_layout(f.read_bytes())
        except Exception as e:  # keep the batch going
            print(f"{f.name}: ERROR {e}", file=sys.stderr)
            rc = 1
            continue
        ref = {**from_document(doc), "ocrSeconds": round(time.time() - t0, 3)}
        # the reference must survive its own format: tokens -> layout text gives back the server's layout text
        again = serialize([p.tokens for p in to_document(DocumentIn.model_validate(ref)).pages])
        if again != text:
            print(f"{f.name}: WARNING tokens do not reproduce the layout text exactly", file=sys.stderr)
            rc = 1
        (out / f"{f.name}.tokens.json").write_text(json.dumps(ref), encoding="utf-8")
        (out / f"{f.name}.layout.txt").write_text(text, encoding="utf-8")
        print(f"{f.name}: {sum(len(p.tokens) for p in doc.pages)} tokens, {ref['ocrSeconds']} s")
    return rc


def pixels(src: Path, out: Path) -> int:
    """Decoded RGB frames of every image (as the server decodes them: EXIF-rotated, RGB) plus the recogniser's
    character list, for tools/web_ocr_check.mjs: the JS port is then tested on identical pixels, so any
    difference is the port's, not the image decoder's."""
    import numpy as np
    from PIL import Image, ImageOps, ImageSequence

    from vaxextract.server import _rec_keys

    out.mkdir(parents=True, exist_ok=True)
    (out / "rec_keys.json").write_text(json.dumps(_rec_keys()), encoding="utf-8")
    files = sorted(f for f in src.rglob("*") if f.suffix.lower() in EXTS - {".pdf"}) if src.is_dir() else [src]
    for f in files:
        frames = []
        for i, frame in enumerate(ImageSequence.Iterator(Image.open(f))):
            if i >= 10:
                break
            rgb = np.ascontiguousarray(np.array(ImageOps.exif_transpose(frame).convert("RGB")))
            (out / f"{f.name}.f{i}.rgb").write_bytes(rgb.tobytes())
            frames.append([rgb.shape[1], rgb.shape[0]])
        (out / f"{f.name}.frames.json").write_text(json.dumps(frames), encoding="utf-8")
    print(f"{len(files)} images -> {out}")
    return 0


def _device_docs(dev: Path):
    """A folder of <name>.tokens.json, or one bundle {name: document} as the browser bench downloads it."""
    if dev.is_file():
        for name, doc in json.loads(dev.read_text(encoding="utf-8")).items():
            yield name, json.dumps(doc)
    else:
        for d in sorted(dev.glob("*.tokens.json")):
            yield d.name[: -len(".tokens.json")], d.read_text(encoding="utf-8")


def compare(ref: Path, dev: Path, show: int) -> int:
    rows = []
    for name, raw in _device_docs(dev):
        r = ref / f"{name}.layout.txt"
        if not r.exists():
            print(f"{name}: no reference (run dump first)", file=sys.stderr)
            continue
        try:
            doc_in = DocumentIn.model_validate_json(raw)
        except Exception as e:
            print(f"{name}: INVALID {e}", file=sys.stderr)
            rows.append((name, 0.0, 0, 0, f"invalid: {str(e).splitlines()[0]}"))
            continue
        ref_doc = DocumentIn.model_validate_json((ref / f"{name}.tokens.json").read_text(encoding="utf-8"))
        a = r.read_text(encoding="utf-8")
        b = serialize([p.tokens for p in to_document(doc_in).pages])
        ratio = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
        note = ", ".join(f"p{x['page']} {x['reason']}" for x in problems(doc_in))
        rows.append((name, ratio, sum(len(p.tokens) for p in ref_doc.pages), sum(len(p.tokens) for p in doc_in.pages), note))
        if show and ratio < 1.0:
            diff = [ln for ln in difflib.unified_diff(a.splitlines(), b.splitlines(), "server", "device", n=0, lineterm="")
                    if ln[:1] in "+-" and ln[:3] not in ("+++", "---")]
            print(f"--- {name} ({ratio:.3f})")
            print("\n".join(diff[:show]))
    if not rows:
        print("nothing to compare")
        return 1
    print(f"\n{'file':60} {'ratio':>6} {'ref':>5} {'dev':>5}  retry")
    for name, ratio, n_ref, n_dev, note in sorted(rows, key=lambda x: x[1]):
        print(f"{name[:60]:60} {ratio:6.3f} {n_ref:5} {n_dev:5}  {note}")
    ratios = [x[1] for x in rows]
    print(f"\n{len(rows)} files, mean ratio {sum(ratios) / len(ratios):.3f}, "
          f"identical {sum(x == 1.0 for x in ratios)}, below 0.95: {sum(x < 0.95 for x in ratios)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="device_tokens")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("src", type=Path)
    d.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("ref", type=Path)
    c.add_argument("dev", type=Path, help="folder of <name>.tokens.json, or a bench bundle .json")
    c.add_argument("--show", type=int, default=0, help="print up to N differing lines per file")
    p = sub.add_parser("pixels")
    p.add_argument("src", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "dump":
        return dump(a.src, a.out)
    return compare(a.ref, a.dev, a.show) if a.cmd == "compare" else pixels(a.src, a.out)


if __name__ == "__main__":
    raise SystemExit(main())
