"""Compare our RapidOCR pipeline with Sarvam Document AI against a truth set.

Three arms, each writes predictions (<out>/<arm>/<file name>.json, the Result.data shape; <file stem>.json with
--report, as report_eval.py reads them):

    rapid           RapidOCR + layout + our LLM            (the production path)
    sarvam_parse    Sarvam Parse (OCR -> markdown) + our LLM (same prompt/rules: isolates the OCR)
    sarvam_extract  Sarvam Extract with a per-document schema (Sarvam end to end, no LLM of ours)
    chandra         Chandra via Datalab Convert (accurate mode, markdown) + our LLM (same prompt/rules)

Truth is either the by-eye checked vax_verify_v2 set (scored here, all arms side by side):

    python tools/sarvam_compare.py results/sarvam_vv2 --docs vax_verify_v2 --truth results/vax_verify_v2_truth.json [--limit 5]

or a kennel report (score each arm with tools/report_eval.py):

    python tools/sarvam_compare.py results/sarvam_cmp --docs dataset newtestdata testingdata results/sheet_docs
        --report results/valid_docs_2026-10-20_to_26.csv
    python tools/report_eval.py results/valid_docs_2026-10-20_to_26.csv results/sarvam_cmp/sarvam_parse

vax_verify_v2 truth: {"correct": {"doc|pet|vaccine|output expiry": printed date}, "fixed": {"doc|pet|vaccine": printed
date or null = not printed}}; doc names are URL-encoded; "fixed" overrides "correct". A truth row is right when the
arm's roll-up expiry (printed date) for that pet and vaccine is one of the accepted dates (none when null).

Needs SARVAM_API_KEY (Sarvam arms) / DATALAB_API_KEY (chandra arm) in env or .env. Chandra markdown is cached in
<out>/chandra_text. Sarvam calls are cached: Parse text in <out>/sarvam_text, Extract answers in
<out>/sarvam_raw, so a rerun only pays for documents not read yet. Per-document seconds and pages go to
<out>/<arm>_timing.csv. Sarvam takes PDF/PNG/JPEG only, so WEBP is sent as PNG.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from report_eval import load_rows  # noqa: E402
from vaxextract import ingest, llm  # noqa: E402
from vaxextract.pipeline import Config, _extract, extract_file, load_dotenv  # noqa: E402
from vaxextract.postprocess import build_data  # noqa: E402
from vaxextract.schema import Meta, RawExtraction, Result  # noqa: E402

MIME = {".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
TERMINAL = {"completed", "partially_completed", "failed", "rejected"}


# ---------- Sarvam SDK (sarvamai) ----------

_CLIENT = None


def _client():
    global _CLIENT
    if _CLIENT is None:
        from sarvamai import SarvamAI
        k = os.environ.get("SARVAM_API_KEY")
        if not k:
            raise SystemExit("SARVAM_API_KEY is not set (env or .env)")
        _CLIENT = SarvamAI(api_subscription_key=k)
    return _CLIENT


def _upload_file(path: Path) -> tuple[str, bytes, str]:
    ext = path.suffix.lower()
    if ext in MIME:
        return path.name, path.read_bytes(), MIME[ext]
    from PIL import Image  # webp and others -> png (Sarvam takes PDF/PNG/JPEG)
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, "PNG")
    return path.stem + ".png", buf.getvalue(), "image/png"


def _wait(job_id: str, kind: str, timeout: float = 600) -> dict:
    """Poll a Doc AI job to a terminal state -> its final status as a dict."""
    t0, st = time.time(), None
    while time.time() - t0 < timeout:
        time.sleep(2)
        st = _client().doc_ai.get_status(job_id)
        if st.status in TERMINAL:
            break
    if st is None or st.status not in ("completed", "partially_completed"):
        raise RuntimeError(f"{kind} job {job_id} ended {st and st.status}: {st and st.model_dump_json()[:400]}")
    return json.loads(st.model_dump_json())


def html_to_text(h: str) -> str:
    """Sarvam's HTML (or markdown with HTML tables) -> lines in our layout format: one table row per line, cells
    joined by ' | ', the shape RapidOCR's layout text has, so our prompt and review checks read both alike."""
    import html as _html
    import re
    h = re.sub(r"(?is)<(script|style)\b.*?</\1>", "", h)
    h = re.sub(r"(?i)</t[dh]>\s*<t[dh][^>]*>", " | ", h)
    h = re.sub(r"(?i)<br\s*/?>|</(tr|p|div|h[1-6]|li|table|thead|tbody|section|header|footer)>", "\n", h)
    h = _html.unescape(re.sub(r"<[^>]+>", "", h))
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in h.splitlines()]  # empty cells stay: columns line up
    return "\n".join(ln for ln in lines if ln.replace("|", "").strip())


def blocks_to_text(pages: list[dict]) -> str:
    """Sarvam's page metadata (blocks with text + box) -> lines in our layout format, built from the blocks instead of
    Sarvam's final HTML, for two reasons seen on vax_verify_v2:
    - the HTML keeps only the first table of a block that holds several (3fbcdedd: the Reminders table was in the
      block's text but not in the HTML);
    - blocks side by side on the same line come out one after the other (80b49e23: the names block, then the due
      dates block), so a name loses its date. Here lines of blocks that sit side by side at the same height are
      joined into one row (' | ' between them, left to right), the way our RapidOCR layout text pairs columns.
    Table blocks keep their own rows (html_to_text); other blocks give one line per text line, its height estimated
    by spreading the block's lines evenly over the block's box."""
    out = []
    for i, page in enumerate(pages, 1):
        items = []  # (y1, y2, x1, x2, text, is_table)
        for b in page.get("blocks") or []:
            c, text = b.get("coordinates") or {}, (b.get("text") or "").strip()
            if not text or not c:
                continue
            if "<table" in text.lower():
                items.append((c["y1"], c["y2"], c["x1"], c["x2"], html_to_text(text), True))
                continue
            if b.get("layout_tag") in ("image", "figure", "picture"):
                continue  # Sarvam writes a caption ("The image shows a signature ..."), not printed text
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            h = (c["y2"] - c["y1"]) / max(len(lines), 1)
            for k, ln in enumerate(lines):
                items.append((c["y1"] + k * h, c["y1"] + (k + 1) * h, c["x1"], c["x2"], ln, False))
        items.sort(key=lambda t: ((t[0] + t[1]) / 2, t[2]))
        rows: list[list[tuple]] = []
        for it in items:
            row = rows[-1] if rows else None
            if (row and not it[5] and not any(r[5] for r in row)
                    and abs((it[0] + it[1]) / 2 - (row[0][0] + row[0][1]) / 2)
                    < 0.5 * min(it[1] - it[0], row[0][1] - row[0][0])
                    and all(it[2] >= r[3] or it[3] <= r[2] for r in row)):  # same height, no horizontal overlap
                row.append(it)
            else:
                rows.append([it])
        if len(pages) > 1:
            out.append(f"=== PAGE {i} ===")
        out += [" | ".join(r[4] for r in sorted(row, key=lambda t: t[2])) for row in rows]
    return "\n".join(out)


def _fetch_zip(job_id: str) -> tuple[str, list[dict]]:
    """A finished parse job's result zip (free to download again) -> (its HTML, its page metadata in page order)."""
    import zipfile
    import httpx
    url = _client().doc_ai.get_download_url(job_id).url
    z = zipfile.ZipFile(io.BytesIO(httpx.get(url, timeout=120).content))
    docs = sorted(n for n in z.namelist() if n.lower().endswith((".html", ".md")) and "/metadata/" not in n)
    if not docs:
        raise RuntimeError(f"parse job {job_id}: no page text in {z.namelist()}")
    metas = sorted(n for n in z.namelist() if "/metadata/" in n and n.endswith(".json"))
    pages = sorted((json.loads(z.read(n)) for n in metas), key=lambda p: p.get("page_num") or 0)
    return "\n\n".join(z.read(n).decode("utf-8", "replace") for n in docs), pages


def sarvam_parse(path: Path, jobs: Path) -> tuple[str, list[dict], dict]:
    """Parse one document -> (Sarvam's HTML/markdown, final status). The job id is written to `jobs` (JSON:
    file name -> job id) the moment the job is submitted, so a later failure never pays for the same document
    twice: the next call collects that job instead. Results come through the download URL (a zip): the SDK's
    get_results(format='html') fails to decode the non-JSON body (sarvamai 0.1.46)."""
    known = json.loads(jobs.read_text(encoding="utf-8")) if jobs.exists() else {}
    job_id = known.get(path.name)
    if not job_id:
        job_id = _client().doc_ai.parse(file=[_upload_file(path)], language="en-IN").job_id
        known[path.name] = job_id
        jobs.parent.mkdir(parents=True, exist_ok=True)
        jobs.write_text(json.dumps(known, indent=1), encoding="utf-8")
    st = _wait(job_id, "parse")
    st["_job_id"] = job_id
    text, pages = _fetch_zip(job_id)
    return text, pages, st



# Sarvam Extract does the job our LLM does: the same raw rows (RawExtraction), with every rule of our system prompt
# (vaxextract/prompt.py, rules 0-7) carried in the field descriptions, since the API takes no free-text prompt. Our
# rules code (postprocess.build_data: expiry rules + every review flag) then runs on those rows, exactly as on the LLM's.

def _definitions(targets: list[str], expansion: dict) -> str:
    """The requested names with their diseases. Only the requested name itself is written as a name: the expansion's
    labels are left out, since 'DHLPP / FVRCP = DHLPP (Canine): ...' led Sarvam to answer 'DHLPP (Canine)' and
    'DHLPP', names outside the enum (14 of 18 documents on vax_verify_v2)."""
    parts = []
    for t in targets:
        alts = expansion.get(t) or []
        if alts:
            parts.append(f"'{t}' stands for " + "; or ".join(
                (f"in a {a['species'].lower()} pet: " if a.get("species") else "") + ", ".join(a.get("diseases") or [])
                for a in alts))
        else:
            parts.append(f"'{t}'")
    names = ", ".join(f"'{t}'" for t in targets)
    return (f"REQUESTED VACCINE NAMES: {names}. A name is always one of these, copied character for character "
            "(spaces and ' / ' included), with nothing added or removed: no species in brackets, never a part of it. "
            "Their diseases: " + ". ".join(parts) + ".")


def extract_schema(targets: list[str], expansion: dict) -> dict:
    s = lambda d: {"type": "string", "description": d}  # noqa: E731
    integer = lambda d: {"type": "integer", "description": d}  # noqa: E731
    obj = lambda d, props: {"type": "object", "description": d, "properties": props}  # noqa: E731
    arr = lambda d, item: {"type": "array", "description": d, "items": item}  # noqa: E731
    defs = _definitions(targets, expansion)
    diseases = list(dict.fromkeys(x for alts in expansion.values() for a in alts or [] for x in a.get("diseases") or []))
    match = obj("One requested vaccine name this item protects against.", {
        "name": {"type": "string", "enum": list(targets),
                 "description": "One of " + ", ".join(f"'{t}'" for t in targets) + ", copied character for "
                                "character. Never a shortened form, a part of it or a species in brackets."},
        "shown_by": s("The letters or words of raw_name that show that name's disease, copied exactly as printed: a "
                      "letter of an abbreviation ('L' of 'DHLPP'), a whole disease word ('Lepto', 'Distemper') or a "
                      "product known to contain it. Words that name no disease ('Combo', 'Combination', 'Vaccine', "
                      "'Annual', 'Booster') show nothing. If no part of raw_name shows the disease, it is not a match."),
        "partial": {"type": "boolean", "description": "True when the item covers only some of the diseases that name "
                    "(or the alternative that fits the pet's species) stands for; false when it shows every one "
                    "(DHLPP fully matches DAP)."},
        "duration_months": integer("The interval printed next to that component inside a combination name, in months; "
                                   "0 when none is printed."),
    })
    cover = obj("One disease of the definitions that this item itself contains.", {
        "disease": {"type": "string", "enum": diseases, "description": "The disease, copied exactly as listed."},
        "shown_by": s("The letters or words of raw_name that show it, copied exactly as printed (a letter of an "
                      "abbreviation, a disease word)."),
    })
    event = obj("One printed vaccine or diagnostic-test line.", {
        "raw_name": s("The item's name copied EXACTLY as printed, character for character: keep every word, "
                      "parenthesis, interval, code and number in it ('Rabies Canine (3yr)', 'DA2PPV+ Rabies, "
                      "#2516470266'), its capitalisation and punctuation; never shorten, expand, correct, translate or "
                      "add words. Only the name: not a date, staff initials, quantity or price from other columns. Keep "
                      "combination names intact: one event per printed line, never split it. In a grouped history "
                      "table the name is printed only on the first row of each group and the following rows start with "
                      "a date: those rows belong to that name (also across pages), so raw_name is that name."),
        "kind": {"type": "string", "enum": ["vaccine", "diagnostic", "other"],
                 "description": "vaccine for vaccinations, diagnostic for tests, other for anything else (exams, "
                                "preventive medications, fees). Heartworm, flea and tick preventives are other even "
                                "when injected. An item marked declined, refused or not given is other."},
        "given_date": s("Date the vaccine was administered, copied EXACTLY as printed (never reformat, convert, compute "
                        "or guess): the date on its row; else the date in a section header or sentence; else, for an "
                        "INVOICE, the invoice date, but only for items charged/performed on that invoice. Items that "
                        "appear ONLY in a reminder / due list have no given date, unless that list has its own 'Last "
                        "done' / 'Last given' / 'Previous' column: that column's date is the given date. A date later "
                        "than the document's own date (printed, report, exam or invoice date) is never a given date: "
                        "it is a due date. A month-and-year date ('11-24', '09/27') is never a given date. Empty "
                        "when not printed."),
        "due_date": s("Next-due / due / expires / valid-until / reminder date of that item, copied EXACTLY as printed. "
                      "A date printed once above several lines applies to every following line until the next date "
                      "(a reminder heading 'Due 02/12/2027' above 'Rabies' and 'Oral Bordetella': both due "
                      "02/12/2027). In a table with separate given and due columns, a row that prints one date has it "
                      "in the column its position under the headers shows; a date in the due column is the due date "
                      "even when the given cell is empty. A date alone on its own line directly below an item's line "
                      "is that item's wrapped date, not a header. A vaccine sticker pasted on a record is that dose: "
                      "its printed 'Exp' date is the due date when no other is printed. NEVER use: the lot or product "
                      "expiry column of a table that prints its own due dates, birth dates, ages, appointment dates, "
                      "tag/serial/microchip/licence numbers, the print date of a document for reminder-only items. If "
                      "the same vaccine appears both as an administered row and in a separate due/reminder list, they "
                      "are separate events: never copy dates between them. Empty when not printed."),
        "interval_text": s("The words of raw_name that print the item's validity interval, copied exactly ('3 Yr', "
                           "'annual', '12 mo'), else empty. A dose number, product code or series number is not an "
                           "interval ('DA2PPvL-1', 'Lepto #1', 'Booster 2')."),
        "duration_months": integer("That interval in months ('3 Yr' -> 36, 'annual' -> 12); 0 when interval_text is "
                                   "empty. Never infer it from typical schedules. When a combination name prints "
                                   "different intervals for its parts ('DA2PP 3yr + Lepto 1yr'), the SHORTEST."),
        "covers": arr("Vaccines only: every disease of the definitions that this item itself contains. Go through the "
                      "name letter by letter and part by part. Another vaccine the name only says it was given with "
                      "('Lepto (with DHPP)') is not contained; nor is a disease after 'no' / 'without'. Empty when "
                      "none. " + defs, cover),
        "matches": arr("Vaccines only: every REQUESTED VACCINE NAME this item protects against. " + defs + " Judge from "
                       "the printed name, product or abbreviation, tolerating OCR misspellings and using the pet's "
                       "species where a name depends on it. The item matches a requested name if its printed name "
                       "shows at least one of that name's diseases; a combination item matches every requested name "
                       "it covers. A disease after 'no', 'without' or 'excluding' ('DHPPV (NO LEPTO)') is not "
                       "covered. A vaccine always matches the requested name of its primary disease, and also matches "
                       "(partial) every combination name that contains one of its diseases: 'Leptospirosis 1 year' "
                       "matches DHLPP. Empty when nothing fits.", match),
    })

    def party(d: str, keys: tuple) -> dict:
        return obj(d, {k: s(f"The {k} as printed; empty if not printed.") for k in keys})

    return obj("ONE veterinary vaccination document (certificate, invoice, history printout, reminder list, "
               "screenshot, phone photo). Never invent values; empty for anything not printed.", {
        "document_type": {"type": "string", "enum": ["vaccine_record", "other"],
                          "description": "other only when the document is not a record of an animal's vaccinations "
                                         "at all: a screenshot of software listing uploaded or scanned documents, "
                                         "statuses and timestamps; a form or letter with no vaccination dates. "
                                         "Certificates, invoices, histories, reminders, booklets and photos of them "
                                         "are vaccine_record, also when hard to read."},
        "pets": arr("One entry per animal.", obj("One animal and its printed vaccine and test lines.", {
            "name": s("The animal's name only, from labels such as Patient, Patient Name, Animal, Pet, 'For:' "
                      "(invoice line items) or the record title ('Ocean's Reminder Records' -> Ocean). No record or "
                      "ID number, no owner surname. Never the owner, veterinarian, signer or clinic name. As printed."),
            **{k: s(f"The pet's {k} as printed; empty if not printed.")
               for k in ("species", "breed", "sex", "weight", "color", "microchipNumber")},
            "events": arr("One entry per printed vaccine or diagnostic-test line: vaccination history rows, "
                          "certificate rows, charged invoice items, reminder / due rows, previous-vaccination blocks. "
                          "Include historical rows, boosters and 'exp:' / reminder lines; go through every line that "
                          "names a vaccine so none is skipped.", event),
        })),
        "owner": party("The pet owner / client.", ("name", "address", "phone", "email")),
        "clinic": party("The veterinary clinic.", ("name", "address", "phone", "email", "website")),
        "veterinarian": party("The veterinarian who signed or performed.", ("name", "licenseNumber")),
    })


def sarvam_extract(path: Path, targets: list[str], expansion: dict, jobs: Path) -> tuple[dict, dict]:
    """Extract one document -> (result, final status); the job id is kept in `jobs` from submission on, as for Parse."""
    known = json.loads(jobs.read_text(encoding="utf-8")) if jobs.exists() else {}
    job_id = known.get(path.name)
    if not job_id:
        job_id = _client().doc_ai.extract(file=[_upload_file(path)],
                                          schema=json.dumps(extract_schema(targets, expansion)),
                                          output_format="json").job_id
        known[path.name] = job_id
        jobs.parent.mkdir(parents=True, exist_ok=True)
        jobs.write_text(json.dumps(known, indent=1), encoding="utf-8")
    st = _wait(job_id, "extract")
    return _client().doc_ai.get_results(job_id).result or {}, st


def _clean(v):
    """Sarvam's schema has no null: empty strings and 0 months mean 'not printed'."""
    if isinstance(v, dict):
        return {k: (None if k == "duration_months" and not x else _clean(x)) for k, x in v.items()}
    if isinstance(v, list):
        return [_clean(x) for x in v]
    return None if isinstance(v, str) and not v.strip() else v


# ---------- arms ----------

def parse_text(path: Path, out: Path) -> tuple[str, dict, float]:
    """Sarvam Parse text for a document (cached) -> (text, status, seconds the parse took). The text is built from the
    page metadata blocks (blocks_to_text), not the HTML. Documents cached before the metadata was kept get it from
    their finished job's zip again (free)."""
    cache = out / "sarvam_text" / f"{path.name}.md"
    meta = out / "sarvam_text" / f"{path.name}.status.json"
    blocks = out / "sarvam_text" / f"{path.name}.pages.json"
    if cache.exists():
        st = json.loads(meta.read_text(encoding="utf-8"))
        if not blocks.exists():
            job_id = st.get("_job_id") or st.get("job_id")
            blocks.write_text(json.dumps(_fetch_zip(job_id)[1]), encoding="utf-8")
        return blocks_to_text(json.loads(blocks.read_text(encoding="utf-8"))), st, st.get("_seconds", 0.0)
    t0 = time.time()
    text, pages, st = sarvam_parse(path, out / "sarvam_parse_jobs.json")
    st["_seconds"] = round(time.time() - t0, 3)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(text, encoding="utf-8")
    blocks.write_text(json.dumps(pages), encoding="utf-8")
    meta.write_text(json.dumps(st), encoding="utf-8")
    return blocks_to_text(pages), st, st["_seconds"]


# ---------- Chandra (Datalab hosted API) ----------

DATALAB_URL = "https://www.datalab.to/api/v1/convert"
DATALAB_MODE = "accurate"  # Datalab's highest mode; its docs say the platform runs an improved Chandra


def markdown_to_text(md: str) -> str:
    """Datalab markdown (pipe tables, maybe HTML tables) -> lines in our layout format (cells joined by ' | ')."""
    import re
    lines = []
    md = "\n".join(re.sub(r"(?i)<br\s*/?>", " ", ln) if ln.lstrip().startswith("|") else ln
                   for ln in md.splitlines())  # a <br> inside a pipe-table cell must not split the row
    md = re.sub(r"\\([\\_*#|\[\]()`-])", r"\1", md)  # markdown escapes (\_ \*)
    for ln in html_to_text(md).splitlines():
        s = ln.strip()
        if re.fullmatch(r"\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?", s):
            continue  # table separator row
        s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)  # image links
        s = re.sub(r"^#+\s*|\*\*|__", "", s)
        if s.startswith("|") or s.endswith("|"):
            s = " | ".join(c.strip() for c in s.strip("|").split("|"))
        if s.replace("|", "").strip():
            lines.append(s)
    return "\n".join(lines)


def datalab_convert(path: Path, jobs: Path) -> dict:
    """One document through Datalab Convert -> the final poll JSON. The request id is written to `jobs` the moment
    it is submitted, so a failure later never pays twice (results stay about a day on Datalab's side)."""
    import requests
    key = os.environ.get("DATALAB_API_KEY")
    if not key:
        raise SystemExit("DATALAB_API_KEY is not set (env or .env)")
    h = {"X-API-Key": key}
    known = json.loads(jobs.read_text(encoding="utf-8")) if jobs.exists() else {}
    check = known.get(path.name)
    if not check:
        name, data, mime = _upload_file(path)  # webp -> png, as for Sarvam
        for _ in range(5):
            r = requests.post(DATALAB_URL, headers=h, files={"file": (name, data, mime)},
                              data={"output_format": "markdown", "mode": DATALAB_MODE,
                                    "disable_image_extraction": "true", "disable_image_captions": "true"},
                              timeout=120)
            if r.status_code != 429:
                break
            time.sleep(30)
        r.raise_for_status()
        j = r.json()
        if not j.get("success", True) or not j.get("request_check_url"):
            raise RuntimeError(f"datalab submit: {str(j)[:300]}")
        check = j["request_check_url"]
        known[path.name] = check
        jobs.parent.mkdir(parents=True, exist_ok=True)
        jobs.write_text(json.dumps(known, indent=1), encoding="utf-8")
    t0, delay = time.time(), 0.5
    while time.time() - t0 < 600:
        time.sleep(delay)
        delay = min(delay * 1.3, 3)
        r = requests.get(check, headers=h, timeout=60)
        if r.status_code == 429:
            continue
        r.raise_for_status()
        j = r.json()
        if j.get("status") == "processing":
            continue
        if j.get("status") != "complete" or j.get("success") is False:
            raise RuntimeError(f"datalab job ended {j.get('status')}: {j.get('error') or str(j)[:300]}")
        if j.get("markdown") is None and j.get("result_url"):
            full = requests.get(j["result_url"], timeout=120).json()  # signed URL: no key header
            j = {**full, **{k: v for k, v in j.items() if v is not None}}
        return j
    raise RuntimeError(f"datalab job {check} timed out")


def chandra_text(path: Path, out: Path) -> tuple[str, dict, float]:
    """Chandra markdown for a document (cached in <out>/chandra_text) -> (layout text, final JSON, seconds)."""
    d = out / "chandra_text"
    cache, meta = d / f"{path.name}.md", d / f"{path.name}.status.json"
    if cache.exists():
        st = json.loads(meta.read_text(encoding="utf-8"))
        return markdown_to_text(cache.read_text(encoding="utf-8")), st, st.get("_seconds", 0.0)
    t0 = time.time()
    j = datalab_convert(path, out / "chandra_jobs.json")
    md = j.pop("markdown", "") or ""
    j.pop("images", None)
    j["_seconds"] = round(time.time() - t0, 3)
    d.mkdir(parents=True, exist_ok=True)
    cache.write_text(md, encoding="utf-8")
    meta.write_text(json.dumps(j, indent=1), encoding="utf-8")
    return markdown_to_text(md), j, j["_seconds"]


def _expansion(cfg: Config, targets: list[str]) -> dict:
    """The requested names' disease definitions our pipeline uses (written once per name list, cached)."""
    return llm.cached_expansion(cfg.primary, targets) or llm.expand_targets(cfg.primary, targets)[0]


def run(arm: str, path: Path, targets: list[str], out: Path, cfg: Config) -> tuple[dict, float, int]:
    t0 = time.time()
    if arm == "rapid":
        res = extract_file(path, cfg, targets=targets)
        return json.loads(res.model_dump_json()), time.time() - t0, res.meta.pages
    if arm == "sarvam_parse":
        text, st, t_ocr = parse_text(path, out)
        pages = int((st.get("usage") or {}).get("pages_total") or 1)
        doc = ingest.Document(pages=[ingest.Page(tokens=[], source="sarvam")] * pages, kind="image")
        t1 = time.time()
        res = _extract(doc, text, cfg, None, targets, t1 - t_ocr, t_ocr)
        return json.loads(res.model_dump_json()), t_ocr + time.time() - t1, pages
    if arm == "chandra":
        text, st, t_ocr = chandra_text(path, out)
        pages = int(st.get("page_count") or 1)
        doc = ingest.Document(pages=[ingest.Page(tokens=[], source="chandra")] * pages, kind="image")
        t1 = time.time()
        res = _extract(doc, text, cfg, None, targets, t1 - t_ocr, t_ocr)
        return json.loads(res.model_dump_json()), t_ocr + time.time() - t1, pages
    if arm == "sarvam_extract":
        # Sarvam reads the rows (as our LLM would); our rules + review flags decide, on Sarvam's own OCR text
        expansion = _expansion(cfg, targets)
        cache = out / "sarvam_raw" / f"{path.name}.json"
        if cache.exists():
            saved = json.loads(cache.read_text(encoding="utf-8"))
        else:
            r, st = sarvam_extract(path, targets, expansion, out / "sarvam_extract_jobs.json")
            saved = {"result": r, "status": st, "seconds": round(time.time() - t0, 3)}
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        text, _, t_parse = parse_text(path, out)
        raw = RawExtraction.model_validate(_clean(saved["result"]))
        data, reasons = build_data(raw, text, None, targets, expansion)
        pages = int((saved["status"].get("usage") or {}).get("pages_total") or 1)
        res = Result(data=data, meta=Meta(tier="sarvam", needsHumanReview=bool(reasons), reviewReasons=reasons,
                                          pages=pages, source="sarvam"))
        # Sarvam's Extract and Parse jobs can run side by side, so the document takes the longer of the two
        return json.loads(res.model_dump_json()), max(saved["seconds"], t_parse), pages
    raise ValueError(arm)


TARGETS_VV2 = ["Rabies", "DHLPP / FVRCP", "Bordetella", "Parvo", "Canine Influenza"]  # vax_verify_v2's batch


def load_truth(path: Path) -> dict[tuple[str, str, str], set]:
    """(doc file name, pet, vaccine) -> accepted printed expiry dates ({None} = the document does not print it)."""
    from urllib.parse import unquote
    t = json.loads(path.read_text(encoding="utf-8"))
    out: dict[tuple[str, str, str], set] = defaultdict(set)
    for k, v in t.get("correct", {}).items():
        d, pet, vac, _ = k.split("|")
        out[(unquote(d), pet, vac)].add(v)
    for k, v in t.get("fixed", {}).items():
        d, pet, vac = k.split("|")
        out[(unquote(d), pet, vac)] = {v}
    return out


def load_sheet_truth(path: Path) -> dict[tuple[str, str, str], set]:
    """The checked vax_verify_v2 report (results/vax_verify_v2_report.xlsx = the Google Sheet "Vaccine expiry
    extraction - vax_verify_v2 report", Results tab). Correct rows: the printed date is the sheet's expiry - 1 day
    (blank = not printed); Wrong rows: the date in "What the document shows"; Not sure rows are left out. A
    "(none found)" row checked Correct means the document has none of the requested vaccines (vaccine "*")."""
    import re
    from datetime import timedelta
    import openpyxl
    rows = list(openpyxl.load_workbook(path, read_only=True)["Results"].iter_rows(values_only=True))
    h = {k: i for i, k in enumerate(rows[0])}
    out: dict[tuple[str, str, str], set] = {}
    for r in rows[1:]:
        if r[h["No."]] is None:
            continue
        check, doc = r[h["Checked against document"]], r[h["Document"]]
        pet = r[h["Pet"]]
        pet = "None" if pet in (None, "(name not printed)") else str(pet)
        vac = r[h["Vaccine"]]
        if check == "Correct":
            exp = r[h["Expiry date"]]
            printed = (exp.date() - timedelta(days=1)).isoformat() if hasattr(exp, "date") else None
            out[(doc, pet, "*" if vac == "(none found)" else vac)] = {printed}
        elif check == "Wrong":
            m = re.search(r"\d{4}-\d{2}-\d{2}", str(r[h["What the document shows"]] or ""))
            out[(doc, pet, vac)] = {m.group(0) if m else None}
    return out


def _first(name) -> str:
    return (str(name or "").strip().split() or [""])[0].lower()


def score(truth: dict, preds: Path) -> tuple[int, int, int, list]:
    """-> (rows right, rows scored, documents fully right, failures). Rows of documents with no prediction count wrong."""
    right, fails, docs_bad, docs = 0, [], set(), set()
    for (doc, pet, vac), ok in sorted(truth.items()):
        docs.add(doc)
        f = preds / f"{doc}.json"
        pets = json.loads(f.read_text(encoding="utf-8"))["data"]["pets"] if f.exists() else None
        got, why = None, ""
        if pets is None:
            why = "no prediction"
        else:
            w = _first(pet)
            same = [p for p in pets if w not in ("", "none") and _first(p.get("name"))
                    and (_first(p.get("name")).startswith(w) or w.startswith(_first(p.get("name"))))]
            cands = same or pets  # name not printed / spelled differently: any pet on the document
            if vac == "*":  # no requested vaccine on the document: right when no expiry was given for any
                got = next((v.get("expirationDate") for p in pets for v in p.get("vaccinations", [])
                            if v.get("expirationDate")), None)
            else:
                dates = [next((v.get("expirationDate") for v in p.get("vaccinations", []) if v.get("name") == vac),
                              None) for p in cands]
                got = next((d for d in dates if d in ok), next((d for d in dates if d), None))
        if pets is not None and got in ok:
            right += 1
        else:
            docs_bad.add(doc)
            fails.append((doc, pet, vac, "/".join(sorted(str(x) for x in ok)), got, why))
    return right, len(truth), len(docs - docs_bad), fails


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--docs", nargs="+", type=Path, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--truth", type=Path, help="vax_verify_v2-style truth JSON (scored here)")
    g.add_argument("--report", type=Path, help="kennel report .csv/.xlsx (score with report_eval.py)")
    ap.add_argument("--targets", nargs="+", default=TARGETS_VV2, help="requested names for --truth documents")
    ap.add_argument("--arms", nargs="+", default=["rapid", "sarvam_parse", "sarvam_extract"],
                    choices=["rapid", "sarvam_parse", "sarvam_extract", "chandra"])
    ap.add_argument("--only", type=Path, help="text file of document names (one per line): run and score just these")
    ap.add_argument("--limit", type=int, help="only the first N documents (a cheap trial)")
    ap.add_argument("--fails", action="store_true", help="list every wrong truth row per arm")
    a = ap.parse_args()

    load_dotenv(Path.cwd() / ".env")
    cfg = Config.from_env()
    files = {p.name: p for d in a.docs for p in d.rglob("*") if p.is_file()}
    targets: dict[str, list[str]] = defaultdict(list)
    truth = None
    if a.truth:
        truth = load_sheet_truth(a.truth) if a.truth.suffix.lower() == ".xlsx" else load_truth(a.truth)
        for doc in sorted({k[0] for k in truth}):
            targets[doc] = list(a.targets)
    else:
        for _pet, vax, _exp, doc in load_rows(a.report):
            if doc and vax not in targets[doc]:
                targets[doc].append(vax)
    only = set(a.only.read_text(encoding="utf-8").split("\n")) - {""} if a.only else None
    docs = [d for d in targets if d in files and (only is None or d in only)][: a.limit]
    missing = [d for d in targets if d not in files]
    if missing:
        print(f"{len(missing)} truth documents not found in {a.docs}", file=sys.stderr)
    if truth is not None and (a.limit or only is not None):
        truth = {k: v for k, v in truth.items() if k[0] in docs}

    summary = []
    for arm in a.arms:
        preds = a.out / arm
        preds.mkdir(parents=True, exist_ok=True)
        tpath = a.out / f"{arm}_timing.csv"
        timing = {}
        if tpath.exists():
            timing = {r["doc"]: r for r in csv.DictReader(open(tpath, encoding="utf-8"))}
        for i, doc in enumerate(docs, 1):
            dst = preds / f"{doc if truth is not None else Path(doc).stem}.json"  # report_eval reads <stem>.json
            if dst.exists():
                continue
            try:
                pred, secs, pages = run(arm, files[doc], targets[doc], a.out, cfg)
            except Exception as e:  # keep the batch going
                print(f"[{arm} {i}/{len(docs)}] {doc}: ERROR {e}", file=sys.stderr)
                continue
            dst.write_text(json.dumps(pred, indent=2), encoding="utf-8")
            timing[doc] = {"doc": doc, "seconds": round(secs, 2), "pages": pages}
            print(f"[{arm} {i}/{len(docs)}] {doc} {secs:.1f}s", file=sys.stderr)
            with open(tpath, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["doc", "seconds", "pages"])
                w.writeheader()
                w.writerows(timing.values())
        t = [r for d, r in timing.items() if d in docs]
        secs = [float(r["seconds"]) for r in t]
        line = {"arm": arm, "docs": len(t), "pages": sum(int(r["pages"]) for r in t),
                "mean_s": sum(secs) / len(secs) if secs else 0.0, "max_s": max(secs, default=0.0)}
        if truth is not None:
            ok, n, docs_ok, fails = score(truth, preds)
            line.update(rows=f"{ok}/{n} ({ok / max(n, 1):.1%})", docs_ok=f"{docs_ok}/{len({k[0] for k in truth})}")
            if a.fails:
                print(f"\n== {arm}: wrong rows ==")
                for doc, pet, vac, want, got, why in fails:
                    print(f"{doc[:44]:44} {str(pet)[:12]:12} {vac[:16]:16} want {want:21} got {got or '-':10} {why}")
        summary.append(line)

    print(f"\n{'Arm':15} {'Docs':>5} {'Pages':>6} {'Mean s/doc':>11} {'Max s':>7}  Rows right            Docs fully right")
    for s_ in summary:
        print(f"{s_['arm']:15} {s_['docs']:5} {s_['pages']:6} {s_['mean_s']:11.1f} {s_['max_s']:7.1f}  "
              f"{s_.get('rows', '-'):21} {s_.get('docs_ok', '-')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
