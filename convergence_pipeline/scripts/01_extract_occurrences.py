#!/usr/bin/env python
"""Stage 01 — extract category occurrences with contexts + morphology (§2).

For every document, find all category mentions (lemma-confirmed via pymorphy3).
For each occurrence store the masked context for C2ST, the [MASK] context for MLM,
±30-token windows, and the morphological case/number/gender of the found form
(required so MLM candidates can agree — §6.2).

Output: outputs/occurrences/category_occurrences.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import common, morph  # noqa: E402
from utils.enum_detector import audit_enum_context  # noqa: E402
from utils.grouping import select_group_key  # noqa: E402

TOKEN_RE = re.compile(r"[А-Яа-яЁёA-Za-z]+(?:-[А-Яа-яЁёA-Za-z]+)*")

# Out-of-category ethnonyms: they appear in enumeration frames ("узбеки киргизы
# дагестанцы") but are NOT among the 12 modelled categories, so render_context
# would leave them as lexical cues and leak the list frame. We mask them too
# (as [TARGET]) to close residual enumeration leakage (§ co-reference).
OOC_ETHNONYM_RE = re.compile(
    r"\b(?:кыргыз\w*|киргиз\w*|кавказ\w*|среднеазиат\w*|центральноазиат\w*|"
    r"дагестан\w*|чечен\w*|ингуш\w*|азиат\w*)\b", re.IGNORECASE)


def ooc_spans(text):
    return [(m.start(), m.end()) for m in OOC_ETHNONYM_RE.finditer(text)]

OUT_COLS = [
    "occ_id", "doc_id", "year", "period", "platform", "source_type",
    "group_key", "group_value",
    "category", "role", "surface_form", "char_start", "char_end",
    "local_context_raw", "local_context_masked", "local_context_mlm",
    "left_context", "right_context",
    "morph_case", "morph_number", "morph_gender", "mlm_eligible",
    "enum_like", "enum_ethnonym_count", "enum_matched_terms", "enum_reason",
]


def norm_ws(s: str) -> str:
    return " ".join(s.split())


def render_context(text, lo, hi, mask_spans, focal, channel):
    """Build a context where EVERY category mention AND every out-of-category
    ethnonym in [lo,hi] is masked, not just the focal one (co-reference + enum
    leakage fix). The focal slot is the fillable marker ([MASK] for MLM,
    [TARGET] for C2ST); all other masked spans become the constant [TARGET]
    placeholder in both channels, so neither the classifier nor the MLM can copy
    a co-present category/ethnonym label. ``mask_spans`` must be sorted; the
    overlap guard keeps output well-formed if spans touch."""
    parts = []
    cur = lo
    for s, e in mask_spans:
        if e <= lo or s >= hi:
            continue
        s2, e2 = max(s, lo, cur), min(e, hi)
        if e2 <= cur:
            continue  # already covered by a previous span
        if s2 > cur:
            parts.append(text[cur:s2])
        if (s, e) == focal:
            parts.append(" [MASK] " if channel == "mlm" else " [TARGET] ")
        else:
            parts.append(" [TARGET] ")
        cur = e2
    parts.append(text[cur:hi])
    return norm_ws("".join(parts))


def build_indexes(cat_cfg: dict):
    lemma2cat: dict[str, str] = {}
    stems: list[str] = []
    roles: dict[str, str] = {}
    for cat, spec in cat_cfg["categories"].items():
        roles[cat] = spec["role"]
        for lem in spec["lemmas"]:
            lemma2cat[lem] = cat
        stems.extend(s.lower() for s in spec["stems"])
    return lemma2cat, sorted(set(stems)), roles


def main():
    cfg = common.load_run_config()
    cat_cfg = common.load_categories()
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=cfg["corpus_csv"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    log = common.get_logger("01_extract_occurrences")
    common.ensure_dirs()
    corpus_path = common.resolve_path(args.corpus)
    if not corpus_path.exists():
        log.error("corpus not found: %s (run 00_build_corpus.py first)", corpus_path)
        sys.exit(1)

    periods = common.periods_from_cfg(cfg)
    window = int(cfg.get("context_window_tokens", 30))
    lemma2cat, stems, roles = build_indexes(cat_cfg)
    log.info("Categories=%d stems=%d window=±%d tokens",
             len(roles), len(stems), window)

    # peek header for group key selection
    header = pd.read_csv(corpus_path, nrows=0).columns.tolist()
    group_key = select_group_key(header, cfg["group_key_priority"], log)
    log.info("group_key=%s", group_key)

    out_path = common.DIRS["occurrences"] / "category_occurrences.csv"
    n_docs = n_occ = n_skip_morph = 0
    per_cat: dict[str, int] = {}
    per_period: dict[str, int] = {}

    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUT_COLS)
        writer.writeheader()

        reader = pd.read_csv(corpus_path, dtype=str, chunksize=50_000,
                             keep_default_na=False)
        for chunk in reader:
            for r in chunk.itertuples(index=False):
                n_docs += 1
                if args.limit and n_docs > args.limit:
                    break
                text = getattr(r, "text", "") or ""
                low = text.lower()
                if not any(s in low for s in stems):
                    continue
                year = int(r.year) if str(r.year).isdigit() else None
                if year is None:
                    continue
                period = common.assign_period(year, periods)
                if period is None:
                    continue
                tokens = list(TOKEN_RE.finditer(text))
                if not tokens:
                    continue
                gval = getattr(r, group_key, "") if group_key in header else ""
                gval = gval or r.doc_id  # fallback to doc_id if blank

                # Pass 1: collect ALL category mentions in the doc, so contexts
                # can mask co-referents, not only the focal token.
                hits = []  # (token_index, start, end, surface, category, case, num, gender)
                for i, tk in enumerate(tokens):
                    tlow = tk.group(0).lower()
                    if not any(tlow.startswith(s) for s in stems):
                        continue
                    res = morph.classify_token(tk.group(0), lemma2cat)
                    if res is None:
                        continue
                    category, _lemma, m_case, m_number, m_gender = res
                    hits.append((i, tk.start(), tk.end(), tk.group(0),
                                 category, m_case, m_number, m_gender))
                if not hits:
                    continue
                cat_spans = [(h[1], h[2]) for h in hits]  # sorted by position
                # add out-of-category ethnonym spans so enumeration co-mentions
                # are masked too; merge + sort for the overlap-safe renderer.
                mask_spans = sorted(set(cat_spans) | set(ooc_spans(text)))

                # Pass 2: emit one row per category mention.
                for (i, cstart, cend, surf, category,
                     m_case, m_number, m_gender) in hits:
                    lo = tokens[max(0, i - window)].start()
                    hi = tokens[min(len(tokens) - 1, i + window)].end()
                    left = norm_ws(text[lo:cstart])
                    right = norm_ws(text[cend:hi])
                    raw = norm_ws(text[lo:hi])
                    focal = (cstart, cend)
                    masked = render_context(text, lo, hi, mask_spans, focal, "masked")
                    mlm = render_context(text, lo, hi, mask_spans, focal, "mlm")

                    eligible = bool(m_case and m_number)
                    if not eligible:
                        n_skip_morph += 1
                    # enum audit runs on the RAW (unmasked) window so the lexical
                    # list-detector can still see the actual ethnonyms.
                    enum = audit_enum_context({
                        "local_context_raw": raw,
                        "left_context": left,
                        "right_context": right,
                    })

                    writer.writerow({
                        "occ_id": f"{r.doc_id}_{cstart}",
                        "doc_id": r.doc_id, "year": year, "period": period,
                        "platform": r.platform, "source_type": r.source_type,
                        "group_key": group_key, "group_value": gval,
                        "category": category, "role": roles[category],
                        "surface_form": surf,
                        "char_start": cstart, "char_end": cend,
                        "local_context_raw": raw,
                        "local_context_masked": masked,
                        "local_context_mlm": mlm,
                        "left_context": left, "right_context": right,
                        "morph_case": m_case or "", "morph_number": m_number or "",
                        "morph_gender": m_gender or "",
                        "mlm_eligible": eligible,
                        "enum_like": enum.enum_like,
                        "enum_ethnonym_count": enum.enum_ethnonym_count,
                        "enum_matched_terms": enum.enum_matched_terms,
                        "enum_reason": enum.enum_reason,
                    })
                    n_occ += 1
                    per_cat[category] = per_cat.get(category, 0) + 1
                    per_period[period] = per_period.get(period, 0) + 1
            if args.limit and n_docs > args.limit:
                break

    log.info("docs scanned=%d occurrences=%d morph-ineligible=%d",
             n_docs, n_occ, n_skip_morph)
    log.info("per category: %s", dict(sorted(per_cat.items(), key=lambda x: -x[1])))
    log.info("per period: %s", {p: per_period.get(p, 0) for p, _, _ in periods})
    common.update_run_config("01_extract_occurrences", {
        "corpus_csv": str(corpus_path), "group_key": group_key,
        "context_window_tokens": window, "n_docs_scanned": n_docs,
        "n_occurrences": n_occ, "n_morph_ineligible": n_skip_morph,
        "mask_all_category_mentions": True,
        "per_category": per_cat,
        "per_period": {p: per_period.get(p, 0) for p, _, _ in periods},
        "periods": [[p, s, e] for p, s, e in periods],
    })
    log.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
