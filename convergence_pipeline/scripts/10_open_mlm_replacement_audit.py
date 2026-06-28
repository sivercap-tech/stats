#!/usr/bin/env python
"""Open-vocabulary MLM replacement audit for masked category contexts.

Unlike stage 05, this does not score a predefined candidate list. It asks the
MLM for the top-k vocabulary tokens at the [MASK] position and aggregates those
open candidates by period.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import common  # noqa: E402


PUNCT_RE = re.compile(r"^[\\W_]+$", re.UNICODE)


def pick_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def clean_token(token: str) -> str:
    return token.replace("##", "").strip()


def is_content_token(token: str) -> bool:
    token = token.strip()
    if not token:
        return False
    if token.startswith("[") and token.endswith("]"):
        return False
    if PUNCT_RE.match(token):
        return False
    if token.startswith("##"):
        return False
    if len(token) == 1 and not token.isalpha():
        return False
    return True


def clipped(text: str, n: int = 260) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "..."


def main() -> None:
    cfg = common.load_run_config()
    mcfg = cfg["mlm"]

    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="мигрант")
    ap.add_argument("--model", default="base", choices=["base", "adapted"])
    ap.add_argument("--model-path", default=mcfg.get("adapted_model_path"))
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--max-contexts-per-period", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--device", default=None)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    log = common.get_logger("10_open_mlm_replacement_audit")
    common.ensure_dirs()

    seed = cfg["seed"] if args.seed is None else args.seed
    model_name = (
        args.model_path
        if args.model == "adapted" and args.model_path
        else mcfg["base_model"]
    )
    device = args.device or pick_device()
    log.info("Open MLM audit model=%s (%s) device=%s", model_name, args.model, device)

    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=args.local_files_only)
    model = AutoModelForMaskedLM.from_pretrained(
        model_name, local_files_only=args.local_files_only
    ).to(device)
    model.eval()

    occ = pd.read_csv(
        common.DIRS["occurrences"] / "category_occurrences.csv",
        dtype=str,
        keep_default_na=False,
    )
    occ = occ[(occ["category"] == args.category) & (occ["mlm_eligible"] == "True")]
    occ = occ[occ["local_context_mlm"].str.contains(r"\[MASK\]", regex=True, na=False)]

    sampled = []
    for period, part in occ.groupby("period", sort=True):
        if len(part) > args.max_contexts_per_period:
            part = part.sample(n=args.max_contexts_per_period, random_state=seed)
        sampled.append(part)
        log.info("period=%s contexts=%d", period, len(part))
    if not sampled:
        raise SystemExit(f"No eligible contexts for category={args.category!r}")
    df = pd.concat(sampled, ignore_index=True)

    out_dir = common.OUTPUTS / "open_mlm_replacements"
    out_dir.mkdir(parents=True, exist_ok=True)

    candidate_stats: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: {
            "top1_count": 0,
            "topk_count": 0,
            "prob_sum": 0.0,
            "rank_sum": 0.0,
            "content_topk_count": 0,
            "content_prob_sum": 0.0,
        }
    )
    period_totals = Counter()
    example_rows = []

    records = df.to_dict("records")
    for start in tqdm(range(0, len(records), args.batch_size), desc="open-mlm"):
        batch = records[start : start + args.batch_size]
        texts = [r["local_context_mlm"] for r in batch]
        enc = tok(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length,
        ).to(device)
        mask_positions = (enc["input_ids"] == tok.mask_token_id).nonzero(as_tuple=False)
        if len(mask_positions) == 0:
            continue
        with torch.no_grad():
            logits = model(**enc).logits

        for i, rec in enumerate(batch):
            row_pos = mask_positions[mask_positions[:, 0] == i]
            if len(row_pos) == 0:
                continue
            pos = int(row_pos[0, 1].item())
            mask_probs = torch.softmax(logits[i, pos], dim=-1)
            vals, ids = torch.topk(mask_probs, k=args.top_k)
            period = rec["period"]
            period_totals[period] += 1

            top_tokens = []
            content_tokens = []
            for rank, (token_id, prob) in enumerate(zip(ids.tolist(), vals.tolist()), start=1):
                token_raw = tok.convert_ids_to_tokens(int(token_id))
                token = clean_token(token_raw)
                key = (period, token)
                st = candidate_stats[key]
                if rank == 1:
                    st["top1_count"] += 1
                st["topk_count"] += 1
                st["prob_sum"] += float(prob)
                st["rank_sum"] += rank
                top_tokens.append(f"{token}:{prob:.4f}")
                if is_content_token(token_raw):
                    st["content_topk_count"] += 1
                    st["content_prob_sum"] += float(prob)
                    content_tokens.append(f"{token}:{prob:.4f}")

            example_rows.append(
                {
                    "period": period,
                    "occ_id": rec.get("occ_id", ""),
                    "surface_form": rec.get("surface_form", ""),
                    "masked_context": clipped(rec.get("local_context_mlm", "")),
                    "top_tokens": "; ".join(top_tokens[:20]),
                    "top_content_tokens": "; ".join(content_tokens[:20]),
                }
            )

    rows = []
    for (period, token), st in candidate_stats.items():
        total = max(period_totals[period], 1)
        rows.append(
            {
                "period": period,
                "candidate": token,
                "n_contexts": total,
                "top1_count": int(st["top1_count"]),
                "top1_share": st["top1_count"] / total,
                "topk_count": int(st["topk_count"]),
                "topk_share": st["topk_count"] / total,
                "prob_sum": st["prob_sum"],
                "mean_prob_over_contexts": st["prob_sum"] / total,
                "mean_rank_when_seen": (
                    st["rank_sum"] / st["topk_count"] if st["topk_count"] else math.nan
                ),
                "content_topk_count": int(st["content_topk_count"]),
                "content_prob_sum": st["content_prob_sum"],
                "is_content_token": bool(st["content_topk_count"] > 0),
            }
        )

    cand = pd.DataFrame(rows)
    if not cand.empty:
        cand = cand.sort_values(
            ["period", "mean_prob_over_contexts", "top1_count"],
            ascending=[True, False, False],
        )

    overall = (
        cand.groupby("candidate", as_index=False)
        .agg(
            n_periods=("period", "nunique"),
            top1_count=("top1_count", "sum"),
            topk_count=("topk_count", "sum"),
            prob_sum=("prob_sum", "sum"),
            content_topk_count=("content_topk_count", "sum"),
            content_prob_sum=("content_prob_sum", "sum"),
            is_content_token=("is_content_token", "max"),
        )
        if not cand.empty
        else pd.DataFrame()
    )
    if not overall.empty:
        total_contexts = sum(period_totals.values())
        overall["n_contexts"] = total_contexts
        overall["top1_share"] = overall["top1_count"] / total_contexts
        overall["topk_share"] = overall["topk_count"] / total_contexts
        overall["mean_prob_over_contexts"] = overall["prob_sum"] / total_contexts
        overall = overall.sort_values(
            ["mean_prob_over_contexts", "top1_count"], ascending=[False, False]
        )

    suffix = f"{args.model}_{args.category}"
    cand_path = out_dir / f"open_replacements_by_period_{suffix}.csv"
    overall_path = out_dir / f"open_replacements_overall_{suffix}.csv"
    examples_path = out_dir / f"open_replacement_examples_{suffix}.csv"
    cand.to_csv(cand_path, index=False)
    overall.to_csv(overall_path, index=False)
    pd.DataFrame(example_rows).to_csv(examples_path, index=False)

    common.update_run_config(
        "10_open_mlm_replacement_audit",
        {
            "category": args.category,
            "model": args.model,
            "model_name": model_name,
            "device": device,
            "top_k": args.top_k,
            "max_contexts_per_period": args.max_contexts_per_period,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
            "n_contexts_total": int(sum(period_totals.values())),
            "period_totals": dict(period_totals),
            "outputs": [str(cand_path), str(overall_path), str(examples_path)],
        },
    )
    log.info("Wrote %s", cand_path)
    log.info("Wrote %s", overall_path)
    log.info("Wrote %s", examples_path)


if __name__ == "__main__":
    main()
