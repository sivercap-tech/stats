#!/usr/bin/env python
"""Stage 05 — directed MLM substitutability with ruBERT (§6).

S_t(B->A) = how well B fits where A actually stood, in period t. Contexts come
from the DESTINATION A (local_context_mlm). Candidate forms are inflected to the
original occurrence's case/number (morphology mandatory). Scoring is a
length-normalized pseudo-log-likelihood over the candidate's subwords (§6.1).

  score_x(B->A) = pll_norm(B_form|x) - pll_norm(A_form|x)
  S_t(B->A)     = mean_x score_x                         (+ cluster-bootstrap CI)
  RelSub_t(B->A)= S_t(B->A) - mean_K S_t(K->A)           (control for shared ctx)

Output: outputs/mlm_substitution/mlm_substitution_results.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import common, morph  # noqa: E402
from utils.grouping import boot_ci  # noqa: E402
from utils.pll import PLLScorer  # noqa: E402


def pick_device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main():
    cfg = common.load_run_config()
    mcfg = cfg["mlm"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=mcfg["model"], choices=["base", "adapted"])
    ap.add_argument("--model-path", default=mcfg.get("adapted_model_path"))
    ap.add_argument("--max-contexts", type=int, default=400,
                    help="cap A-contexts per (A, period) for tractability")
    ap.add_argument("--n-boot", type=int, default=mcfg["n_boot"])
    ap.add_argument("--pll-agg", choices=["length", "sum"], default=mcfg.get("pll_agg", "length"),
                    help="subword aggregation: 'length'=per-subword mean (legacy), "
                         "'sum'=joint word log-prob (fixes length-norm artefact)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    log = common.get_logger("05_mlm_substitution")
    common.ensure_dirs()
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    max_sub = mcfg["max_subwords"]
    controls = mcfg["control_replacements"]
    directions = [tuple(d) for d in mcfg["directions"]]
    min_n = cfg["min_n_mlm"]

    model_name = (args.model_path if args.model == "adapted" and args.model_path
                  else mcfg["base_model"])
    device = args.device or pick_device()
    log.info("MLM model=%s (%s) device=%s", model_name, args.model, device)

    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name).to(device)
    scorer = PLLScorer(model, tok, device, max_subwords=max_sub, agg=args.pll_agg)
    log.info("PLL aggregation = %s", args.pll_agg)
    cls_id, sep_id = tok.cls_token_id, tok.sep_token_id
    MAXLEN = 480

    occ = pd.read_csv(common.DIRS["occurrences"] / "category_occurrences.csv",
                      dtype=str, keep_default_na=False)
    occ = occ[occ["mlm_eligible"] == "True"]

    destinations = sorted({a for _, a in directions})
    cand_categories = sorted(set([c for d in directions for c in d]) | set(controls))

    # cache: (lemma, case, number) -> subword ids (or None / 'TOOLONG')
    form_cache: dict[tuple, object] = {}

    def cand_ids_for(lemma, case, number):
        key = (lemma, case, number)
        if key in form_cache:
            return form_cache[key]
        form = morph.inflect_form(lemma, case, number)
        if form is None:
            form_cache[key] = None
            return None
        ids = scorer.candidate_subwords(form)
        if len(ids) == 0 or len(ids) > max_sub:
            form_cache[key] = "TOOLONG"
            return "TOOLONG"
        form_cache[key] = ids
        return ids

    rows = []
    n_skip_morph_total = n_skip_tok_total = 0

    for a in destinations:
        for plabel, ps, pe in common.periods_from_cfg(cfg):
            ctx_df = occ[(occ.category == a) & (occ.period == plabel)]
            if len(ctx_df) == 0:
                continue
            if len(ctx_df) > args.max_contexts:
                ctx_df = ctx_df.sample(n=args.max_contexts, random_state=seed)

            # per-context pll matrix over candidate categories
            groups, pll_rows = [], []
            n_skip_tok = 0
            for r in tqdm(ctx_df.itertuples(index=False),
                          total=len(ctx_df), desc=f"{a} {plabel}", leave=False):
                ctxt = r.local_context_mlm
                if "[MASK]" not in ctxt:
                    continue
                left_text, right_text = ctxt.split("[MASK]", 1)
                left_ids = [cls_id] + tok.encode(left_text, add_special_tokens=False)
                right_ids = tok.encode(right_text, add_special_tokens=False) + [sep_id]
                left_ids = left_ids[-(MAXLEN // 2):]
                right_ids = right_ids[:(MAXLEN // 2)]
                case, number = r.morph_case or None, r.morph_number or None

                row_scores = {}
                bad = False
                for cat in cand_categories:
                    ids = cand_ids_for(cat, case, number)
                    if ids is None:
                        bad = True
                        break
                    if ids == "TOOLONG":
                        n_skip_tok += 1
                        row_scores[cat] = np.nan
                        continue
                    pll, _ = scorer.pll_norm(left_ids, right_ids, ids)
                    row_scores[cat] = pll
                if bad:
                    continue
                groups.append(r.group_value)
                pll_rows.append(row_scores)

            if not pll_rows:
                continue
            pll_df = pd.DataFrame(pll_rows)
            groups = np.array(groups)
            n_ctx = len(pll_df)
            n_groups = int(len(np.unique(groups)))
            n_skip_tok_total += n_skip_tok

            # control offset per context: mean_K (pll_K - pll_A)
            ctrl_cols = [k for k in controls if k in pll_df.columns]
            ctrl_offset = (pll_df[ctrl_cols].sub(pll_df[a], axis=0)).mean(axis=1)

            for b, dest in directions:
                if dest != a:
                    continue
                if b not in pll_df.columns:
                    continue
                if n_ctx < min_n:
                    log.warning("n_contexts=%d < min_n for %s->%s %s (kept, flagged)",
                                n_ctx, b, a, plabel)
                score_x = (pll_df[b] - pll_df[a]).values
                relsub_x = score_x - ctrl_offset.values
                S_mean = float(np.nanmean(score_x))
                Rel_mean = float(np.nanmean(relsub_x))

                # cluster bootstrap by group
                uniq = np.unique(groups)
                by_g = {g: np.where(groups == g)[0] for g in uniq}
                S_boot, R_boot = [], []
                for _ in range(args.n_boot):
                    samp = rng.choice(uniq, size=len(uniq), replace=True)
                    ridx = np.concatenate([by_g[g] for g in samp])
                    S_boot.append(np.nanmean(score_x[ridx]))
                    R_boot.append(np.nanmean(relsub_x[ridx]))
                s_lo, s_hi = boot_ci(S_boot)
                r_lo, r_hi = boot_ci(R_boot)

                rows.append({
                    "period": plabel, "source_b": b, "dest_a": a,
                    "mlm_model": args.model, "n_contexts": n_ctx,
                    "n_groups": n_groups,
                    "S_mean": S_mean, "S_ci_lo": s_lo, "S_ci_hi": s_hi,
                    "RelSub_mean": Rel_mean, "RelSub_ci_lo": r_lo, "RelSub_ci_hi": r_hi,
                    "n_skipped_morph": 0, "n_skipped_token": n_skip_tok,
                })
                log.info("%s %s->%s S=%.3f [%.3f,%.3f] RelSub=%.3f [%.3f,%.3f] n=%d",
                         plabel, b, a, S_mean, s_lo, s_hi, Rel_mean, r_lo, r_hi, n_ctx)

    out = pd.DataFrame(rows)
    # base -> mlm_substitution_results.csv; adapted -> *_adapted.csv so the two
    # model runs coexist and figure 3 (base vs adapted) can compare them.
    suffix = "_adapted" if args.model == "adapted" else ""
    out_path = common.DIRS["mlm"] / f"mlm_substitution_results{suffix}.csv"
    out.to_csv(out_path, index=False)
    common.update_run_config("05_mlm_substitution", {
        "model": args.model, "model_name": model_name, "device": device,
        "max_contexts": args.max_contexts, "n_boot": args.n_boot,
        "max_subwords": max_sub, "pll_agg": args.pll_agg,
        "control_replacements": controls,
        "directions": [list(d) for d in directions],
        "n_skipped_token_total": n_skip_tok_total, "n_rows": len(out),
    })
    log.info("Wrote %s (%d rows)", out_path, len(out))


if __name__ == "__main__":
    main()
