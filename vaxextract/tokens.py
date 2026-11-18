"""Device token contract (docs/TOKEN_SPEC.md): the apps and websites read the file on the device (OCR or PDF
text layer) and send only words with their boxes; the server turns them into the same Document its own ingest
builds, so layout, prompt, LLM and rules stay one implementation."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .ingest import Document, Page, _sideways, join_wrapped_parens, letters_look_shifted
from .layout import Token, polygon_to_token

SPEC_VERSION = 1
MAX_PAGES = 50  # ingest's max_text_pages; devices cap OCR pages at 10 themselves
MAX_TOKENS_PER_PAGE = 5000


class TokenIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str
    poly: Optional[list[list[float]]] = None  # OCR: 4 corners, clockwise from top-left
    box: Optional[list[float]] = None  # text layer (or OCR without corners): [x0, y0, x1, y1]
    slope: float = 0.0  # with `box` only: dy/dx of the top edge
    conf: float = 1.0
    line: Optional[int] = None  # text layer: index of the PDF text line the word belongs to
    style: Optional[list[float]] = None  # text layer: [font size, colour as 0xRRGGBB int]

    @model_validator(mode="after")
    def _geometry(self):
        if (self.poly is None) == (self.box is None):
            raise ValueError("give exactly one of 'poly' or 'box'")
        if self.poly is not None and (len(self.poly) != 4 or any(len(p) != 2 for p in self.poly)):
            raise ValueError("'poly' must be 4 [x, y] points")
        if self.box is not None and len(self.box) != 4:
            raise ValueError("'box' must be [x0, y0, x1, y1]")
        if self.style is not None and len(self.style) != 2:
            raise ValueError("'style' must be [font size, colour]")
        return self

    def to_token(self) -> Token:
        if self.poly is not None:
            t = polygon_to_token(self.poly, self.text, self.conf)
        else:
            x0, y0, x1, y1 = self.box
            t = Token(self.text, min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), self.conf, slope=self.slope)
        if self.style is not None:
            t.style = (round(self.style[0], 1), int(self.style[1]))
        return t


class PageIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source: Literal["text_layer", "ocr"]
    width: Optional[float] = None  # informational; coordinates may use any unit, consistent within a page
    height: Optional[float] = None
    tokens: list[TokenIn] = Field(default_factory=list, max_length=MAX_TOKENS_PER_PAGE)


class DocumentIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    version: int = SPEC_VERSION
    kind: Literal["pdf", "image"]
    pages: list[PageIn] = Field(min_length=1, max_length=MAX_PAGES)
    ocrSeconds: Optional[float] = None  # time the device spent reading the file (reported in meta)
    engine: Optional[str] = None  # device OCR engine and version, e.g. 'rapidocr-dart/ppocrv4'

    @model_validator(mode="after")
    def _version(self):
        if self.version != SPEC_VERSION:
            raise ValueError(f"unsupported token spec version {self.version} (server speaks {SPEC_VERSION})")
        return self


def _page_tokens(p: PageIn) -> list[Token]:
    if p.source == "text_layer" and any(t.line is not None for t in p.tokens):
        lines: dict = {}
        for i, t in enumerate(p.tokens):  # a word without a line id stands alone (negative keys never follow)
            lines.setdefault(t.line if t.line is not None else -1 - i, []).append(t.to_token())
        return join_wrapped_parens(lines, lambda k: k + 1 if k >= 0 else None)
    return [t.to_token() for t in p.tokens]


def to_document(d: DocumentIn) -> Document:
    return Document([Page(_page_tokens(p), p.source) for p in d.pages], d.kind)


def problems(d: DocumentIn) -> list[dict]:
    """Pages the device must read again before the server can extract them: a text layer of letter-shifted
    words (re-read it with OCR), or an OCR page read sideways (rotate it 90 degrees both ways and keep the
    reading with the higher sum of conf x characters)."""
    out = []
    for i, p in enumerate(d.pages):
        if p.source == "text_layer" and letters_look_shifted(" ".join(t.text for t in p.tokens)):
            out.append({"page": i, "reason": "ocr_required"})
        elif p.source == "ocr" and _sideways([t.to_token() for t in p.tokens]):
            out.append({"page": i, "reason": "rotate"})
    return out


def from_document(doc: Document, engine: str = "rapidocr-python") -> dict:
    """The server's own reading of a file in the device format: the reference a device port is compared with.
    Text-layer words come out with the parenthesis join already applied, so they carry no line ids. Values are
    not rounded: on borderline pages a 0.01 px shift moves a cell to the neighbouring row."""
    def tok(t: Token) -> dict:
        d = {"text": t.text, "box": [t.x0, t.y0, t.x1, t.y1], "conf": t.conf}
        if t.slope:
            d["slope"] = t.slope
        if t.style is not None:
            d["style"] = [t.style[0], t.style[1]]
        return d

    return {"version": SPEC_VERSION, "kind": doc.kind, "engine": engine,
            "pages": [{"source": p.source, "tokens": [tok(t) for t in p.tokens]} for p in doc.pages]}
