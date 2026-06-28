#!/usr/bin/env python
"""Stage 06 — keyness / log-ratio and JSD (§7).

Keyness primary effect sizes are log-ratio and weighted log-odds (Monroe et al.
informative Dirichlet prior). Log-likelihood is computed for RANKING ONLY — not
significance — because comments are over-dispersed and G2 p-values are deflated
(§7.1). JSD measures distributional closeness with cluster-bootstrap CIs (§7.2).

Features come from masked contexts (target word -> [TARGET]) so comparisons
reflect surrounding discourse, not the category word itself.

Outputs: outputs/stats/keyness_results.csv, outputs/stats/jsd_results.csv
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import common  # noqa: E402

WORD_RE = re.compile(r"[а-яё]+", re.IGNORECASE)
STOP = set("target mask и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по "
           "только ее мне было вот от меня еще нет о из ему когда даже ну да ли если уже или ни был "
           "до вас уж вам там потом себя ничего ей может они тут где есть надо для мы тебя их чем эта "
           "это эти этот эту был была были быть".split())


def tokens(text, ngram=1):
    toks = [w.lower() for w in WORD_RE.findall(text) if w.lower() not in STOP and len(w) > 2]
    if ngram == 1:
        return toks
    return [" ".join(p) for p in zip(toks, toks[1:])]


def counts_for(texts, ngram=1):
    c = Counter()
    for t in texts:
        c.update(tokens(t, ngram))
    return c


def keyness_table(ca: Counter, cb: Counter, ftype: str, top=400):
    na, nb = sum(ca.values()), sum(cb.values())
    vocab = set(ca) | set(cb)
    combined = {w: ca.get(w, 0) + cb.get(w, 0) for w in vocab}
    keep = [w for w, _ in sorted(combined.items(), key=lambda x: -x[1])[:top]]
    a0 = sum(combined.values())  # informative Dirichlet prior mass
    rows = []
    for w in keep:
        a, b = ca.get(w, 0), cb.get(w, 0)
        pa = (a + 0.5) / (na + 0.5)
        pb = (b + 0.5) / (nb + 0.5)
        log_ratio = float(np.log2(pa / pb))
        # Dunning log-likelihood (ranking only)
        ea = na * (a + b) / (na + nb)
        eb = nb * (a + b) / (na + nb)
        ll = 0.0
        if a > 0:
            ll += a * np.log(a / ea)
        if b > 0:
            ll += b * np.log(b / eb)
        ll = float(2 * ll) * (1 if log_ratio >= 0 else -1)
        # Monroe weighted log-odds with informative Dirichlet prior (combined counts)
        aw = combined[w]
        d_a = np.log((a + aw)) - np.log((na + a0 - a - aw))
        d_b = np.log((b + aw)) - np.log((nb + a0 - b - aw))
        delta = d_a - d_b
        var = 1.0 / (a + aw) + 1.0 / (b + aw)
        wlo = float(delta / np.sqrt(var))
        rows.append({"feature": w, "feature_type": ftype, "count_a": a,
                     "count_b": b, "log_ratio": log_ratio,
                     "log_likelihood": ll, "weighted_log_odds": wlo})
    return rows


def _jsd(pa, pb):
    pa = pa + 1e-9
    pb = pb + 1e-9
    pa = pa / pa.sum()
    pb = pb / pb.sum()
    return float(jensenshannon(pa, pb, base=2) ** 2)


def dist_over(series_a, series_b, levels):
    pa = series_a.value_counts().reindex(levels, fill_value=0).values.astype(float)
    pb = series_b.value_counts().reindex(levels, fill_value=0).values.astype(float)
    return _jsd(pa, pb)


def _group_count_matrix(df, col, levels):
    """Rows = groups, cols = distribution levels; cell = count. Used to make the
    cluster bootstrap a fast numpy group-resample + sum (no pandas concat)."""
    lvl_idx = {lv: i for i, lv in enumerate(levels)}
    codes = df[col].map(lvl_idx)
    keep = codes.notna().values
    codes = codes[keep].astype(int).values
    gcodes, guniq = pd.factorize(df["group_value"].values[keep])
    M = np.zeros((len(guniq), len(levels)), dtype=np.float64)
    np.add.at(M, (gcodes, codes), 1.0)
    return M


def jsd_boot(df_a, df_b, levels, col, seed, n_boot=30):
    rng = np.random.default_rng(seed)
    Ma = _group_count_matrix(df_a, col, levels)
    Mb = _group_count_matrix(df_b, col, levels)
    if Ma.shape[0] == 0 or Mb.shape[0] == 0:
        return (float("nan"), float("nan"))
    vals = []
    for _ in range(n_boot):
        ia = rng.integers(0, Ma.shape[0], Ma.shape[0])
        ib = rng.integers(0, Mb.shape[0], Mb.shape[0])
        vals.append(_jsd(Ma[ia].sum(0), Mb[ib].sum(0)))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    cfg = common.load_run_config()
    log = common.get_logger("06_stats_keyness_jsd")
    common.ensure_dirs()
    seed = cfg["seed"]
    occ = pd.read_csv(common.DIRS["occurrences"] / "category_occurrences.csv",
                      dtype=str, keep_default_na=False)
    periods = [p for p, _, _ in common.periods_from_cfg(cfg)
               if (occ.period == p).any()]
    early, late = periods[0], periods[-1]
    log.info("keyness early=%s late=%s", early, late)

    # discovery clusters (optional)
    clusters_path = common.DIRS["discovery"] / "clusters.csv"
    if clusters_path.exists():
        cl = pd.read_csv(clusters_path, dtype=str)
        occ = occ.merge(cl[["occ_id", "cluster_id"]], on="occ_id", how="left")
    else:
        occ["cluster_id"] = "NA"
        log.warning("No clusters.csv; JSD over clusters will be trivial.")

    # ---------------- keyness ----------------
    def masked(cat, period=None):
        m = occ.category == cat
        if period:
            m &= occ.period == period
        return occ[m]["local_context_masked"].tolist()

    krows = []

    def add_comparison(name, pa, pb, ca_name, cb_name, texts_a, texts_b):
        for ng, ft in [(1, "token"), (2, "bigram")]:
            ca = counts_for(texts_a, ng)
            cb = counts_for(texts_b, ng)
            for row in keyness_table(ca, cb, ft):
                krows.append({"comparison": name, "period_a": pa, "period_b": pb,
                              "category_a": ca_name, "category_b": cb_name, **row})

    for cat in ["таджик", "узбек", "мигрант"]:
        add_comparison(f"{cat}_late_vs_early", late, early, cat, cat,
                       masked(cat, late), masked(cat, early))
    add_comparison("таджик_vs_американец", late, late, "таджик", "американец",
                   masked("таджик", late), masked("американец", late))
    add_comparison("таджик_vs_армянин", late, late, "таджик", "армянин",
                   masked("таджик", late), masked("армянин", late))
    add_comparison("мигрант_vs_таджик", late, late, "мигрант", "таджик",
                   masked("мигрант", late), masked("таджик", late))

    kdf = pd.DataFrame(krows)[["comparison", "period_a", "period_b", "category_a",
                               "category_b", "feature", "feature_type", "count_a",
                               "count_b", "log_ratio", "log_likelihood",
                               "weighted_log_odds"]]
    kdf.to_csv(common.DIRS["stats"] / "keyness_results.csv", index=False)
    log.info("keyness rows=%d", len(kdf))

    # ---------------- JSD ----------------
    # top-ngram level set (global, masked context unigrams)
    global_terms = [w for w, _ in counts_for(occ["local_context_masked"], 1).most_common(200)]
    occ["_topterm"] = occ["local_context_masked"].apply(
        lambda t: next((w for w in tokens(t, 1) if w in set(global_terms)), "OTHER"))

    jrows = []
    pairs = [(a, b) for a, b, _ in cfg["c2st_pairs"]]
    cluster_levels = sorted(occ["cluster_id"].dropna().unique())
    src_levels = sorted(occ["source_type"].unique())
    term_levels = global_terms + ["OTHER"]
    dist_specs = [("cluster", "cluster_id", cluster_levels),
                  ("top_ngram", "_topterm", term_levels),
                  ("source_type", "source_type", src_levels)]

    for a, b in pairs:
        for plabel, _, _ in common.periods_from_cfg(cfg):
            da = occ[(occ.category == a) & (occ.period == plabel)]
            db = occ[(occ.category == b) & (occ.period == plabel)]
            if len(da) < cfg["min_n_keyness"] or len(db) < cfg["min_n_keyness"]:
                continue
            n_groups = len(set(da.group_value) | set(db.group_value))
            for dtype, col, levels in dist_specs:
                jsd = dist_over(da[col], db[col], levels)
                lo, hi = jsd_boot(da, db, levels, col, seed, n_boot=30)
                jrows.append({"period": plabel, "category_a": a, "category_b": b,
                              "distribution_type": dtype, "jsd": jsd,
                              "jsd_ci_lo": lo, "jsd_ci_hi": hi,
                              "n_a": len(da), "n_b": len(db), "n_groups": n_groups})

    jdf = pd.DataFrame(jrows)
    jdf.to_csv(common.DIRS["stats"] / "jsd_results.csv", index=False)
    log.info("jsd rows=%d", len(jdf))
    common.update_run_config("06_stats_keyness_jsd", {
        "early": early, "late": late, "n_keyness_rows": len(kdf),
        "n_jsd_rows": len(jdf),
        "jsd_distribution_types": [d for d, _, _ in dist_specs],
    })


if __name__ == "__main__":
    main()
