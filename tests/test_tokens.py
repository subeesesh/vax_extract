from datetime import date

import pytest
from pydantic import ValidationError

from vaxextract import llm
from vaxextract.ingest import Document, Page, join_wrapped_parens
from vaxextract.layout import Token, serialize
from vaxextract.llm import LlmConfig
from vaxextract.pipeline import Config, extract_document
from vaxextract.schema import RawExtraction
from vaxextract.tokens import DocumentIn, from_document, problems, to_document


def _box(text, x0, y0, x1, y1, **kw):
    return {"text": text, "box": [x0, y0, x1, y1], **kw}


def test_poly_and_box_tokens_lay_out_like_server_tokens():
    doc = DocumentIn.model_validate({"kind": "image", "pages": [{"source": "ocr", "tokens": [
        {"text": "RABIES 3YR", "poly": [[10, 100], [200, 100], [200, 120], [10, 120]], "conf": 0.98},
        _box("08/10/2026", 400, 101, 520, 121),
    ]}]})
    page = to_document(doc).pages[0]
    assert (page.source, [t.text for t in page.tokens]) == ("ocr", ["RABIES 3YR", "08/10/2026"])
    assert serialize([page.tokens]).splitlines()[1] == "RABIES 3YR | 08/10/2026"


def test_token_geometry_is_validated():
    with pytest.raises(ValidationError):
        DocumentIn.model_validate({"kind": "image", "pages": [{"source": "ocr", "tokens": [{"text": "x"}]}]})
    with pytest.raises(ValidationError):  # both geometries
        DocumentIn.model_validate({"kind": "image", "pages": [{"source": "ocr", "tokens": [
            {"text": "x", "box": [0, 0, 1, 1], "poly": [[0, 0], [1, 0], [1, 1], [0, 1]]}]}]})
    with pytest.raises(ValidationError):  # unknown spec version
        DocumentIn.model_validate({"version": 99, "kind": "pdf", "pages": [{"source": "ocr"}]})


def test_text_layer_line_ids_rejoin_wrapped_parenthesis():
    """The device sends PDF words with their line ids; the server applies the same rejoin rule as its own reader."""
    doc = DocumentIn.model_validate({"kind": "pdf", "pages": [{"source": "text_layer", "tokens": [
        _box("LEPTO", 10, 100, 60, 110, line=0), _box("(1", 65, 100, 80, 110, line=0),
        _box("01/02/2026", 300, 100, 380, 110, line=1),
        _box("YR)", 12, 112, 40, 122, line=2),
    ]}]})
    texts = [t.text for t in to_document(doc).pages[0].tokens]
    assert texts == ["LEPTO", "(1", "01/02/2026", "YR)"]  # line 2 does not follow line 0: no join
    doc.pages[0].tokens[2].line, doc.pages[0].tokens[3].line = 2, 1
    texts = [t.text for t in to_document(doc).pages[0].tokens]
    assert texts == ["LEPTO", "(1 YR)", "01/02/2026"]


def test_join_wrapped_parens_leaves_long_tails():
    lines = {0: [Token("Note", 0, 0, 30, 10), Token("(see", 35, 0, 60, 10)],
             1: [Token(w, 0, 12, 10, 22) for w in ("a", "b", "c", "d)")]}
    assert [t.text for t in join_wrapped_parens(lines, lambda k: k + 1)] == ["Note", "(see", "a", "b", "c", "d)"]


def test_reference_round_trip_reproduces_layout_text():
    tilted = Token("DHPP 1YR", 10, 100, 200, 130, 0.9, slope=0.05)
    badge = Token("Historical", 210, 100, 280, 112, style=(8.0, 0xFF0000))
    doc = Document([Page([tilted, badge, Token("01/01/2026", 300, 104, 380, 114, style=(10.0, 0))], "ocr")], "image")
    ref = from_document(doc)
    assert serialize([p.tokens for p in to_document(DocumentIn.model_validate(ref)).pages]) == serialize([doc.pages[0].tokens])


def test_problems_ask_device_to_reread():
    shifted = " ".join(["5DELHV", "GLVWHPSHU", "SDUYRYLUXV"] * 20)
    sideways = [_box("word", 10, i * 100, 30, i * 100 + 90) for i in range(6)]
    doc = DocumentIn.model_validate({"kind": "pdf", "pages": [
        {"source": "text_layer", "tokens": [_box(w, 0, 0, 10, 10) for w in shifted.split()]},
        {"source": "ocr", "tokens": sideways},
        {"source": "ocr", "tokens": [_box("Rabies vaccine", 0, 0, 200, 20)]}]})
    assert problems(doc) == [{"page": 0, "reason": "ocr_required"}, {"page": 1, "reason": "rotate"}]


def test_extract_document_runs_the_same_pipeline(monkeypatch):
    seen = {}

    def fake_extract(cfg, text, targets):
        seen["text"] = text
        return RawExtraction.model_validate({"pets": [{"name": "Luna", "events": [{
            "raw_name": "RABIES 3YR", "kind": "vaccine", "given_date": "08/10/2026", "due_date": "08/10/2029"}]}]}), \
            {"prompt_tokens": 10, "completion_tokens": 5}

    monkeypatch.setattr(llm, "extract", fake_extract)
    doc = to_document(DocumentIn.model_validate({"kind": "image", "pages": [{"source": "ocr", "tokens": [
        _box("Patient: Luna", 10, 50, 150, 70), _box("RABIES 3YR", 10, 100, 150, 120),
        _box("08/10/2026", 300, 100, 400, 120), _box("08/10/2029", 450, 100, 550, 120)]}]}))
    res = extract_document(doc, Config(primary=LlmConfig("u", "k", "m")), today=date(2026, 10, 2), ocr_seconds=1.5)
    assert "RABIES 3YR | 08/10/2026 | 08/10/2029" in seen["text"]
    assert res.data.pets[0].name == "Luna" and res.meta.sources == ["ocr"]
    assert res.meta.ocrSeconds == 1.5 and res.tokenUsage.totalTokens == 15
