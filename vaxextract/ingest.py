"""File bytes -> pages of layout tokens. PDF text layers are used when present (no OCR cost)."""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .layout import Token
from .preprocess import preprocess


@dataclass
class Page:
    tokens: list[Token]
    source: str  # "text_layer" | "ocr"


@dataclass
class Document:
    pages: list[Page]
    kind: str  # "pdf" | "image"


def _ocr_once(rgb: np.ndarray, get_ocr: Callable) -> list[Token]:
    gray = preprocess(rgb)
    return get_ocr().run(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))


def _sideways(tokens: list[Token]) -> bool:
    """A page photographed turned 90 degrees: the detector boxes its text lines as tall, narrow strips."""
    words = [t for t in tokens if len(t.text.strip()) >= 4]
    tall = sum((t.y1 - t.y0) > 1.5 * (t.x1 - t.x0) for t in words)
    return len(words) >= 5 and tall >= 0.5 * len(words)


def _read_quality(tokens: list[Token]) -> float:
    return sum(t.conf * len(t.text.strip()) for t in tokens)


def _ocr_rgb(rgb: np.ndarray, get_ocr: Callable) -> list[Token]:
    tokens = _ocr_once(rgb, get_ocr)
    if _sideways(tokens):  # read it turned both ways; keep the reading the recognizer is surest of
        turned = [_ocr_once(np.ascontiguousarray(np.rot90(rgb, k)), get_ocr) for k in (1, 3)]
        tokens = max([tokens, *turned], key=_read_quality)
    return tokens


_BREAKS = {0, 9, 32, 0xA0, 0xFFFE, 0xFFFF}
_INVISIBLE = 3  # FPDF_TEXTRENDERMODE_INVISIBLE
_FPDF_ANNOT = 0x01


@dataclass
class _TextLayer:
    tokens: list[Token]
    chars: int  # printed characters
    invisible: int  # of them, drawn invisibly (a scanner's OCR layer laid over the scan)
    text: str


def _text_layer(page) -> _TextLayer:
    """Words of a PDF text layer (PDFium), each tagged with its first character's (font size, 0xRRGGBB fill)
    so the layout can split a differently styled label printed next to a name (a 'Historical' badge). A table
    cell wrapped inside an open parenthesis ('LEPTO (1' / 'YR)') is put back on its first line, where the name
    starts: only a short tail that closes the parenthesis, so paragraphs keep their lines.
    The same PDFium calls as the device ports (device/web/pdf.js, device/app/lib/src/pdf.dart)."""
    import ctypes

    import pypdfium2.raw as pr

    h = pr.FPDF_GetPageHeightF(page)
    tp = pr.FPDFText_LoadPage(page)
    rect = pr.FS_RECTF()
    r, g, b, a = (ctypes.c_uint() for _ in range(4))
    lines: dict[int, list[Token]] = {}
    text: list[str] = []
    chars = invisible = line = 0
    new_line = False
    cur: Token | None = None

    def end():
        nonlocal cur
        if cur is not None:
            lines.setdefault(line, []).append(cur)
        cur = None

    try:
        for i in range(pr.FPDFText_CountChars(tp)):
            u = pr.FPDFText_GetUnicode(tp, i)
            if u in (10, 13):
                end()
                new_line = True
                text.append("\n")
                continue
            if u in _BREAKS:
                end()
                text.append(" ")
                continue
            chars += 1
            obj = pr.FPDFText_GetTextObject(tp, i)
            if obj and pr.FPDFTextObj_GetTextRenderMode(obj) == _INVISIBLE:
                invisible += 1
            if not pr.FPDFText_GetLooseCharBox(tp, i, rect):
                continue
            x0, y0, x1, y1 = rect.left, h - rect.top, rect.right, h - rect.bottom
            ch = chr(u)
            text.append(ch)
            if new_line:
                end()
                line += 1
                new_line = False
            if cur is None:
                color = 0
                if pr.FPDFText_GetFillColor(tp, i, r, g, b, a):
                    color = (r.value << 16) | (g.value << 8) | b.value
                size = round(pr.FPDFText_GetFontSize(tp, i) * 10) / 10
                cur = Token(ch, x0, y0, x1, y1, style=(size, color))
            else:
                cur.text += ch
                cur.x0, cur.y0, cur.x1, cur.y1 = min(cur.x0, x0), min(cur.y0, y0), max(cur.x1, x1), max(cur.y1, y1)
        end()
    finally:
        pr.FPDFText_ClosePage(tp)
    return _TextLayer(join_wrapped_parens(lines, lambda k: k + 1), chars, invisible, "".join(text))


def _render_rgb(page, dpi: int = 200) -> np.ndarray:
    """The page drawn on white at `dpi`, annotations included, as RGB."""
    import ctypes

    import pypdfium2.raw as pr

    z = dpi / 72
    w = int(np.ceil(pr.FPDF_GetPageWidthF(page) * z - 1e-3))
    h = int(np.ceil(pr.FPDF_GetPageHeightF(page) * z - 1e-3))
    bmp = pr.FPDFBitmap_Create(w, h, 0)
    try:
        pr.FPDFBitmap_FillRect(bmp, 0, 0, w, h, 0xFFFFFFFF)
        pr.FPDF_RenderPageBitmap(bmp, page, 0, 0, w, h, 0, _FPDF_ANNOT)
        stride = pr.FPDFBitmap_GetStride(bmp)
        buf = ctypes.string_at(pr.FPDFBitmap_GetBuffer(bmp), stride * h)
        bgrx = np.frombuffer(buf, dtype=np.uint8).reshape(h, stride)[:, : w * 4].reshape(h, w, 4)
        return np.ascontiguousarray(bgrx[:, :, 2::-1])  # BGRx -> RGB
    finally:
        pr.FPDFBitmap_Destroy(bmp)


def join_wrapped_parens(lines: dict, next_key: Callable) -> list[Token]:
    """Text-layer lines (key -> words in reading order) -> words, with a table cell wrapped inside an open
    parenthesis ('LEPTO (1' / 'YR)') put back on its first line: only a short tail (<= 3 words, starting
    under the line's first word) that closes the parenthesis. Shared by the server's own PDF reader and the
    device token path (tokens.py), so the rule lives in one place."""
    lines = dict(lines)
    toks: list[Token] = []
    for k in list(lines):
        row = lines.pop(k, None)
        if not row:
            continue
        text = " ".join(t.text for t in row)
        nxt = lines.get(next_key(k))
        if nxt and text.count("(") > text.count(")") and len(nxt) <= 3 \
                and abs(nxt[0].x0 - row[0].x0) < row[0].y1 - row[0].y0:
            both = text + " ".join(t.text for t in nxt)
            if both.count("(") == both.count(")"):
                row[-1].text += " " + " ".join(t.text for t in lines.pop(next_key(k)))
        toks += row
    return toks


def _text_layer_usable(tl: _TextLayer) -> bool:
    """False for a text layer that is worse than our own OCR: an invisible layer laid over a scan by the
    scanner's OCR (dates come out as '10t12t2026'), or a font without a usable character map, whose words
    decode letter-shifted ('5DELHV' for 'Rabies'). Real text has about 35-45 % vowels among its letters,
    shifted text about 10 %; short pages of abbreviations (DHPP, DA2PP) are not judged."""
    if tl.chars and tl.invisible > tl.chars / 2:
        return False
    return not letters_look_shifted(tl.text)


def letters_look_shifted(text: str) -> bool:
    """Words decoded through a font without a usable character map: ~10 % vowels instead of 35-45 %."""
    letters = [c for c in text.lower() if "a" <= c <= "z"]
    return len(letters) >= 150 and sum(c in "aeiou" for c in letters) / len(letters) < 0.2


def load(data: bytes, get_ocr: Callable, max_pages: int = 10, min_words: int = 15,
         max_text_pages: int = 50) -> Document:
    """`max_pages` caps the pages that need OCR; text-layer PDF pages cost no OCR, so long text PDFs
    (patient histories) are read up to `max_text_pages`."""
    if data[:5] == b"%PDF-":
        import pypdfium2 as pdfium  # PDFium (BSD/Apache), the engine the browser and Flutter ports use too

        doc = pdfium.PdfDocument(data)
        pages, n_ocr = [], 0
        try:
            for i in range(min(len(doc), max_text_pages)):
                page = doc[i]
                try:
                    tl = _text_layer(page.raw)
                    if len(tl.tokens) >= min_words and _text_layer_usable(tl):
                        pages.append(Page(tl.tokens, "text_layer"))
                        continue
                    if n_ocr >= max_pages:
                        continue
                    n_ocr += 1
                    pages.append(Page(_ocr_rgb(_render_rgb(page.raw), get_ocr), "ocr"))
                finally:
                    page.close()
        finally:
            doc.close()
        return Document(pages, "pdf")

    from PIL import Image, ImageOps, ImageSequence

    img = Image.open(io.BytesIO(data))
    pages = []
    for i, frame in enumerate(ImageSequence.Iterator(img)):
        if i >= max_pages:
            break
        rgb = np.array(ImageOps.exif_transpose(frame).convert("RGB"))
        pages.append(Page(_ocr_rgb(rgb, get_ocr), "ocr"))
    return Document(pages, "image")

