"""A tiny PDF writer for tests: Helvetica text at given spots, sizes, colours and render modes (3 = invisible).
Coordinates are PDF points from the page's top left, y at the text baseline (baseline origin, like most PDF tools)."""
from __future__ import annotations

from dataclasses import dataclass

W, H = 595, 842


@dataclass
class Text:
    x: float
    y: float
    text: str
    size: float = 11
    color: tuple = (0, 0, 0)
    mode: int = 0


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make(pages: list[list[Text]]) -> bytes:
    objs: list[bytes] = [b"", b""]  # 1 catalog, 2 page tree: filled in last
    font = len(objs) + 1
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    kids = []
    for texts in pages:
        ops = []
        for t in texts:
            r, g, b = t.color
            ops.append(f"BT /F1 {t.size} Tf {t.mode} Tr {r} {g} {b} rg 1 0 0 1 {t.x} {H - t.y} Tm ({_esc(t.text)}) Tj ET")
        stream = "\n".join(ops).encode("latin-1")
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        content = len(objs)
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W} {H}] /Contents {content} 0 R "
                    f"/Resources << /Font << /F1 {font} 0 R >> >> >>".encode())
        kids.append(len(objs))
    objs[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>".encode()
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def lines_pdf(lines: list[str], size: float = 11, mode: int = 0, x: float = 60, y: float = 72, step: float = 18) -> bytes:
    return make([[Text(x, y + i * step, ln, size, mode=mode) for i, ln in enumerate(lines)]])
