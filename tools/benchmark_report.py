"""One table for every extraction path run by tools/sarvam_compare.py on the same documents and the same truth.

    python tools/benchmark_report.py results/benchmark_2026-11-16 --truth results/vax_verify_v2_report.xlsx
        [--only results/benchmark_2026-11-16/docs.txt] [--out results/benchmark_2026-11-16/benchmark.csv]

Per path: expiry dates right, documents fully right, documents sent to human review, wrong dates that were NOT sent
to review (the errors a client would see), time per document (mean, median, 95th percentile) and cost per 1,000
documents. Cost uses the rates of the CEO cost doc: Gemini Flash-Lite $0.10 / $0.40 per million input / output
tokens, Sarvam Parse Rs 0.50 and Extract Rs 1.00 per page, Datalab Convert (Chandra, accurate mode) $7.50 per
1,000 pages, Rs 88 = $1. OCR on our own CPU is counted as free.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sarvam_compare import load_sheet_truth, load_truth, score  # noqa: E402

INR_PER_USD = 88.0
GEMINI_IN, GEMINI_OUT = 0.10 / 1e6, 0.40 / 1e6  # $ per token
SARVAM_PARSE, SARVAM_EXTRACT = 0.50, 1.00  # Rs per page
DATALAB_ACCURATE = 7.50 / 1000 * INR_PER_USD  # Rs per page

PATHS = {  # arm folder -> (label, where the document goes)
    "rapid": ("RapidOCR + Gemini (ours)", "Our server (OCR); Google (LLM)"),
    "sarvam_parse": ("Sarvam OCR + Gemini", "Sarvam, India (OCR); Google (LLM)"),
    "sarvam_extract": ("Sarvam Extract (end to end)", "Sarvam, India"),
    "chandra": ("Chandra OCR + Gemini", "Datalab, US (OCR); Google (LLM)"),
}


def _cost_inr(arm: str, pred: dict, pages: int) -> float:
    u = pred.get("tokenUsage") or {}
    llm = (u.get("inputTokens", 0) * GEMINI_IN + u.get("outputTokens", 0) * GEMINI_OUT) * INR_PER_USD
    if arm == "rapid":
        return llm
    if arm == "sarvam_parse":
        return llm + SARVAM_PARSE * pages
    if arm == "chandra":
        return llm + DATALAB_ACCURATE * pages
    return (SARVAM_EXTRACT + SARVAM_PARSE) * pages  # Extract + the Parse text our review checks read


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bench", type=Path)
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--only", type=Path, help="document names, one per line (default: <bench>/docs.txt)")
    ap.add_argument("--out", type=Path, help="CSV to write (default: <bench>/benchmark.csv)")
    a = ap.parse_args()
    only_f = a.only or a.bench / "docs.txt"
    docs = set(only_f.read_text(encoding="utf-8").split("\n")) - {""}
    truth = load_sheet_truth(a.truth) if a.truth.suffix.lower() == ".xlsx" else load_truth(a.truth)
    truth = {k: v for k, v in truth.items() if k[0] in docs}
    tdocs = {k[0] for k in truth}

    rows = []
    for arm, (label, where) in PATHS.items():
        preds = a.bench / arm
        if not preds.is_dir():
            continue
        timing = {}
        tpath = a.bench / f"{arm}_timing.csv"
        if tpath.exists():
            timing = {r["doc"]: r for r in csv.DictReader(open(tpath, encoding="utf-8"))}
        ok, n, docs_ok, fails = score(truth, preds)
        flagged, costs, secs, missing = set(), [], [], 0
        for d in tdocs:
            f = preds / f"{d}.json"
            if not f.exists():
                missing += 1
                continue
            pred = json.loads(f.read_text(encoding="utf-8"))
            meta = pred.get("meta") or {}
            if meta.get("needsHumanReview"):
                flagged.add(d)
            pages = int((timing.get(d) or {}).get("pages") or meta.get("pages") or 1)
            costs.append(_cost_inr(arm, pred, pages))
            if d in timing:
                secs.append(float(timing[d]["seconds"]))
        wrong_unflagged = sum(1 for f in fails if f[0] not in flagged)
        rows.append({
            "path": label, "docs_run": len(tdocs) - missing, "dates_right": f"{ok}/{n}",
            "dates_right_pct": round(100 * ok / max(n, 1), 1), "docs_fully_right": f"{docs_ok}/{len(tdocs)}",
            "docs_to_review": f"{len(flagged)}/{len(tdocs) - missing}",
            "wrong_dates_not_flagged": wrong_unflagged, "wrong_dates_flagged": len(fails) - wrong_unflagged,
            "mean_s": round(statistics.mean(secs), 1) if secs else "", "median_s": round(statistics.median(secs), 1) if secs else "",
            "p95_s": round(_pct(secs, 0.95), 1) if secs else "",
            "inr_per_1000_docs": round(1000 * statistics.mean(costs)) if costs else "", "data_goes_to": where,
        })

    out = a.out or a.bench / "benchmark.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(tdocs)} documents, {len(truth)} truth dates -> {out}")
    for r in rows:
        print(" | ".join(f"{k}={v}" for k, v in r.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
