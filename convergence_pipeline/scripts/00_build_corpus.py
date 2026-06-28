#!/usr/bin/env python
"""Stage 00 — build data/corpus.csv from the raw merged YouTube comments (§0).

Maps the raw comment schema onto the pipeline's required corpus schema:
    comment_id        -> doc_id
    published_at[:4]  -> year         (COMMENT date; locked project constraint)
    "youtube"         -> platform
    is_reply          -> source_type  ("reply" | "comment")
    text              -> text
    video_id          -> video_id     (primary group key)
    video_channel     -> channel_id
    author_channel_id -> author_id

Required corpus columns (§0): doc_id, year, platform, source_type, text.
Recommended grouping columns kept when present: video_id, channel_id, author_id.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import common  # noqa: E402

OUT_COLS = ["doc_id", "year", "platform", "source_type", "text",
            "video_id", "channel_id", "author_id"]


def truthy(v) -> bool:
    return str(v).strip().lower() in {"true", "1", "yes", "y"}


def main():
    cfg = common.load_run_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=cfg["source_csv"])
    ap.add_argument("--out", default=cfg["corpus_csv"])
    ap.add_argument("--min-chars", type=int, default=cfg.get("min_text_chars", 15))
    ap.add_argument("--limit", type=int, default=0, help="cap rows for a smoke run")
    args = ap.parse_args()

    log = common.get_logger("00_build_corpus")
    common.ensure_dirs()
    src = common.resolve_path(args.source)
    out = common.resolve_path(args.out)
    platform = cfg.get("platform", "youtube")

    if not src.exists():
        log.error("Source CSV not found: %s", src)
        sys.exit(1)

    log.info("Reading %s", src)
    usecols = ["comment_id", "published_at", "is_reply", "text",
               "video_id", "video_channel", "author_channel_id"]

    seen: set[str] = set()
    n_in = n_out = n_short = n_badyear = n_dup = 0
    years: dict[str, int] = {}

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUT_COLS)
        writer.writeheader()
        reader = pd.read_csv(src, usecols=usecols, dtype=str,
                             chunksize=100_000, keep_default_na=False)
        for chunk in reader:
            for r in chunk.itertuples(index=False):
                n_in += 1
                cid = (r.comment_id or "").strip()
                text = (r.text or "").strip()
                pub = (r.published_at or "").strip()
                if not cid or cid in seen:
                    n_dup += 1
                    continue
                if len(text) < args.min_chars:
                    n_short += 1
                    continue
                yr = pub[:4]
                if not (yr.isdigit() and len(yr) == 4):
                    n_badyear += 1
                    continue
                seen.add(cid)
                writer.writerow({
                    "doc_id": cid,
                    "year": yr,
                    "platform": platform,
                    "source_type": "reply" if truthy(r.is_reply) else "comment",
                    "text": text,
                    "video_id": (r.video_id or "").strip(),
                    "channel_id": (r.video_channel or "").strip(),
                    "author_id": (r.author_channel_id or "").strip(),
                })
                years[yr] = years.get(yr, 0) + 1
                n_out += 1
                if args.limit and n_out >= args.limit:
                    break
            if args.limit and n_out >= args.limit:
                break

    log.info("rows in=%d out=%d | dropped: dup=%d short=%d bad_year=%d",
             n_in, n_out, n_dup, n_short, n_badyear)
    log.info("year distribution: %s",
             {y: years[y] for y in sorted(years)})
    common.update_run_config("00_build_corpus", {
        "source_csv": str(src), "corpus_csv": str(out),
        "min_text_chars": args.min_chars, "n_docs": n_out,
        "year_distribution": {y: years[y] for y in sorted(years)},
        "limit": args.limit,
    })
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()
