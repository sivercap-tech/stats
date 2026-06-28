#!/usr/bin/env python
"""Stage 08 — required figures (§10). Each figure guards against missing inputs.

1 C2ST distinguishability over time (D + null band; embed vs ngram panels)
2 Directed substitutability over time (RelSub + CI)
3 Base vs adapted MLM (delta bars)            [only if both model runs present]
4 JSD over time (target vs controls + CI)
5 Cluster distribution heatmap (categories x clusters)
6 Slope comparison (target vs control band), forest-style
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import common  # noqa: E402

FIG = common.DIRS["figures"]


def _periods_order(cfg):
    return [p for p, _, _ in common.periods_from_cfg(cfg)]


def fig_c2st(cfg, log):
    path = common.DIRS["c2st"] / "c2st_results.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    order = [p for p in _periods_order(cfg) if p in set(df.period)]
    channels = sorted(df.channel.unique())
    fig, axes = plt.subplots(1, len(channels), figsize=(7 * len(channels), 5),
                             squeeze=False)
    for ax, ch in zip(axes[0], channels):
        sub = df[df.channel == ch]
        for (a, b), g in sub.groupby(["term_a", "term_b"]):
            g = g.set_index("period").reindex(order)
            ax.plot(order, g["D_mean"], marker="o", label=f"{a}–{b}")
        # null band (D from acc_null_hi)
        nb = sub.groupby("period")["acc_null_hi"].mean().reindex(order)
        ax.fill_between(order, 0, 2 * (nb.values - 0.5), color="grey", alpha=0.15,
                        label="perm null (D)")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"C2ST distinguishability — {ch}")
        ax.set_ylabel("D = 2(acc-0.5)")
        ax.set_xlabel("period")
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "c2st_distinguishability_over_time.png", dpi=130)
    plt.close(fig)
    log.info("fig1 c2st done")


def fig_relsub(cfg, log):
    path = common.DIRS["mlm"] / "mlm_substitution_results.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    order = [p for p in _periods_order(cfg) if p in set(df.period)]
    fig, ax = plt.subplots(figsize=(8, 5))
    for (b, a), g in df.groupby(["source_b", "dest_a"]):
        g = g.set_index("period").reindex(order)
        ax.plot(order, g["RelSub_mean"], marker="o", label=f"{b}→{a}")
        ax.fill_between(order, g["RelSub_ci_lo"], g["RelSub_ci_hi"], alpha=0.12)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title("Directed substitutability RelSub over time")
    ax.set_ylabel("RelSub (B→A, control-adjusted)")
    ax.set_xlabel("period")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "directed_substitutability_over_time.png", dpi=130)
    plt.close(fig)
    log.info("fig2 relsub done")


def fig_base_vs_adapted(cfg, log):
    base = common.DIRS["mlm"] / "mlm_substitution_results.csv"
    adapted = common.DIRS["mlm"] / "mlm_substitution_results_adapted.csv"
    if not (base.exists() and adapted.exists()):
        log.info("fig3 skipped (need both base + adapted MLM runs)")
        return
    b = pd.read_csv(base); a = pd.read_csv(adapted)
    key = ["period", "source_b", "dest_a"]
    m = b.merge(a, on=key, suffixes=("_base", "_adapt"))
    m["delta"] = m["RelSub_mean_adapt"] - m["RelSub_mean_base"]
    m["lab"] = m["source_b"] + "→" + m["dest_a"] + " " + m["period"]
    fig, ax = plt.subplots(figsize=(9, max(4, 0.3 * len(m))))
    ax.barh(m["lab"], m["delta"], color="steelblue")
    ax.axvline(0, color="k", lw=0.6)
    ax.set_title("RelSub: adapted − base")
    fig.tight_layout()
    fig.savefig(FIG / "base_vs_adapted_relsub.png", dpi=130)
    plt.close(fig)
    log.info("fig3 base-vs-adapted done")


def fig_jsd(cfg, log):
    path = common.DIRS["stats"] / "jsd_results.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    df = df[df.distribution_type == "cluster"]
    if df.empty:
        return
    order = [p for p in _periods_order(cfg) if p in set(df.period)]
    fig, ax = plt.subplots(figsize=(8, 5))
    for (a, b), g in df.groupby(["category_a", "category_b"]):
        g = g.set_index("period").reindex(order)
        ax.plot(order, g["jsd"], marker="o", label=f"{a}–{b}")
        ax.fill_between(order, g["jsd_ci_lo"], g["jsd_ci_hi"], alpha=0.1)
    ax.set_title("JSD over clusters, over time")
    ax.set_ylabel("JSD (bits)")
    ax.set_xlabel("period")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "jsd_over_time.png", dpi=130)
    plt.close(fig)
    log.info("fig4 jsd done")


def fig_cluster_heatmap(cfg, log):
    path = common.DIRS["discovery"] / "clusters.csv"
    if not path.exists():
        return
    df = pd.read_csv(path, dtype=str)
    df = df[df.cluster_id != "-1"]
    if df.empty:
        return
    ct = pd.crosstab(df.category, df.cluster_id, normalize="index")
    # keep most populated clusters for readability
    top = df.cluster_id.value_counts().head(25).index.tolist()
    ct = ct[[c for c in ct.columns if c in top]]
    fig, ax = plt.subplots(figsize=(max(8, 0.5 * ct.shape[1]), 0.5 * ct.shape[0] + 2))
    im = ax.imshow(ct.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(ct.shape[1])); ax.set_xticklabels(ct.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(ct.shape[0])); ax.set_yticklabels(ct.index, fontsize=8)
    ax.set_title("Category × cluster (row-normalized proportions)")
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    fig.savefig(FIG / "cluster_distribution_heatmap.png", dpi=130)
    plt.close(fig)
    log.info("fig5 heatmap done")


def fig_slopes(cfg, log):
    path = common.DIRS["effects"] / "did_effects.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    df = df[df["mode"] == "slope"]
    if df.empty:
        return
    metrics = list(df.metric.unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4), squeeze=False)
    for ax, met in zip(axes[0], metrics):
        sub = df[df.metric == met]
        y = range(len(sub))
        ax.errorbar(sub["target_value"], list(y), fmt="o", color="crimson")
        cmean = sub["control_mean"].iloc[0]
        csd = sub["control_sd"].iloc[0]
        ax.axvline(cmean, color="grey", ls="--", label="control mean slope")
        ax.axvspan(cmean - csd, cmean + csd, color="grey", alpha=0.15, label="±1sd control band")
        ax.set_yticks(list(y)); ax.set_yticklabels(sub["target_pair"], fontsize=8)
        ax.set_title(f"{met} slope vs control band")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "slope_comparison.png", dpi=130)
    plt.close(fig)
    log.info("fig6 slopes done")


def main():
    cfg = common.load_run_config()
    log = common.get_logger("08_make_figures")
    common.ensure_dirs()
    for fn in (fig_c2st, fig_relsub, fig_base_vs_adapted, fig_jsd,
               fig_cluster_heatmap, fig_slopes):
        try:
            fn(cfg, log)
        except Exception as e:  # noqa: BLE001
            log.warning("%s failed: %s", fn.__name__, e)
    common.update_run_config("08_make_figures", {"figures_dir": str(FIG)})


if __name__ == "__main__":
    main()
