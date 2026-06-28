#!/usr/bin/env python
"""Stage 07 — difference-in-differences by slope (§8).

For each main metric (C2ST D, RelSub, JSD) and each target pair, fit a linear
trend over periods and compare its slope to the control pairs' slopes:

    Effect = slope(target) - mean slope(controls)

Endpoint (early-late) deltas are computed as a secondary, noise-sensitive mode.
Significance is judged against the control band (controls act as the empirical
null), with Holm/BH correction inside the primary family (§3, §8).

Sign conventions (§8):
    C2ST  : positive effect = distinguishability falling faster than controls
    RelSub: positive effect = directed substitutability rising faster
    JSD   : positive effect = distributions converging faster

Output: outputs/effects/did_effects.csv
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import linregress

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import common  # noqa: E402


def slope(period_index, values):
    if len(values) < 2 or np.all(np.isnan(values)):
        return float("nan")
    mask = ~np.isnan(values)
    if mask.sum() < 2:
        return float("nan")
    return float(linregress(np.asarray(period_index)[mask],
                            np.asarray(values)[mask]).slope)


def _slope_map(d, period_x):
    """Slope of d's present points under a period->x assignment."""
    pts = [(period_x[p], v) for p, v in d.items()
           if p in period_x and not (isinstance(v, float) and np.isnan(v))]
    if len(pts) < 2:
        return float("nan")
    xs = np.array([x for x, _ in pts]); ys = np.array([y for _, y in pts])
    return float(linregress(xs, ys).slope)


def perm_pvalue(pmap, tl, controls, periods, pidx, sign, eff_obs, max_perms=720):
    """Exact (<=720) permutation null for did_effect: jointly shuffle the time
    labels (period->midpoint-year) shared by target and controls, recompute
    did_effect = sign*slope(target) - sign*mean slope(controls), and report the
    fraction of |perm effect| >= |observed effect|. With 5 periods this is exact
    (5! = 120), giving a real p-value instead of the control-band floor (~1/6)."""
    if np.isnan(eff_obs):
        return float("nan")
    base_x = [pidx[p] for p in periods]
    perms = list(itertools.permutations(base_x))
    if len(perms) > max_perms:
        rng = np.random.default_rng(0)
        perms = [perms[i] for i in rng.choice(len(perms), max_perms, replace=False)]
    td = pmap.get(tl, {})
    cds = [pmap.get(cl, {}) for cl in controls]
    hits = tot = 0
    for perm in perms:
        px = {p: perm[i] for i, p in enumerate(periods)}
        ts = _slope_map(td, px)
        cs = [s for s in (_slope_map(cd, px) for cd in cds) if not np.isnan(s)]
        if np.isnan(ts) or not cs:
            continue
        eff_p = sign * ts - sign * float(np.mean(cs))
        tot += 1
        if abs(eff_p) >= abs(eff_obs) - 1e-12:
            hits += 1
    return (hits / tot) if tot else float("nan")


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * p[i]
        prev = max(prev, min(val, 1.0))
        adj[i] = prev
    return adj


def pair_label(a, b):
    return f"{a}–{b}"


def main():
    cfg = common.load_run_config()
    log = common.get_logger("07_did_effects")
    common.ensure_dirs()

    # x-coordinate for the slope is the period MIDPOINT YEAR, so 3-year bins and
    # 1-year bins are spaced correctly on the time axis (§8).
    periods = [p for p, _, _ in common.periods_from_cfg(cfg)]
    pidx = {p: (s + e) / 2.0 for p, s, e in common.periods_from_cfg(cfg)}

    targets = [pair_label(a, b) for a, b in cfg["did"]["target_pairs"]]
    controls = [pair_label(a, b) for a, b in cfg["did"]["control_pairs"]]
    target_map = {pair_label(a, b): (a, b) for a, b in cfg["did"]["target_pairs"]}
    control_map = {pair_label(a, b): (a, b) for a, b in cfg["did"]["control_pairs"]}

    # ---- assemble metric series: metric -> pair_label -> {period: value} ----
    series: dict[str, dict[str, dict[str, float]]] = {"C2ST": {}, "RelSub": {}, "JSD": {}}

    # C2ST D (embed channel)
    c2st_path = common.DIRS["c2st"] / "c2st_results.csv"
    if c2st_path.exists():
        c = pd.read_csv(c2st_path)
        c = c[c.channel == "embed"]
        for _, r in c.iterrows():
            lbl = pair_label(r.term_a, r.term_b)
            series["C2ST"].setdefault(lbl, {})[r.period] = r.D_mean

    # RelSub: target pair мигрант–X uses direction X->мигрант
    mlm_path = common.DIRS["mlm"] / "mlm_substitution_results.csv"
    if mlm_path.exists():
        m = pd.read_csv(mlm_path)
        for _, r in m.iterrows():
            lbl = pair_label(r.dest_a, r.source_b)  # мигрант–X when X->мигрант
            series["RelSub"].setdefault(lbl, {})[r.period] = r.RelSub_mean

    # JSD (cluster distribution)
    jsd_path = common.DIRS["stats"] / "jsd_results.csv"
    if jsd_path.exists():
        j = pd.read_csv(jsd_path)
        j = j[j.distribution_type == "cluster"]
        for _, r in j.iterrows():
            lbl = pair_label(r.category_a, r.category_b)
            series["JSD"].setdefault(lbl, {})[r.period] = r.jsd

    rows = []
    for metric, pmap in series.items():
        # control slopes / endpoints (the empirical null band)
        ctrl_slopes, ctrl_endpoints = [], []
        for cl in controls:
            d = pmap.get(cl, {})
            vals = [d.get(p, np.nan) for p in periods]
            ctrl_slopes.append(slope([pidx[p] for p in periods], vals))
            present = [p for p in periods if p in d]
            if len(present) >= 2:
                ctrl_endpoints.append(d[present[0]] - d[present[-1]])
        ctrl_slopes = np.array([s for s in ctrl_slopes if not np.isnan(s)])
        cmean = float(np.nanmean(ctrl_slopes)) if ctrl_slopes.size else float("nan")
        csd = float(np.nanstd(ctrl_slopes)) if ctrl_slopes.size else float("nan")
        clo = float(np.min(ctrl_slopes)) if ctrl_slopes.size else float("nan")
        chi = float(np.max(ctrl_slopes)) if ctrl_slopes.size else float("nan")

        raw_p, staged = [], []
        for tl in targets:
            d = pmap.get(tl, {})
            vals = [d.get(p, np.nan) for p in periods]
            tslope = slope([pidx[p] for p in periods], vals)
            present = [p for p in periods if p in d]
            tend = (d[present[0]] - d[present[-1]]) if len(present) >= 2 else float("nan")

            # slope sign so that "+ = convergence-like": C2ST falling => negative
            # raw slope; flip C2ST and JSD so rising effect == converging.
            sign = -1.0 if metric in ("C2ST", "JSD") else 1.0
            eff = sign * tslope - sign * cmean
            outside = bool(ctrl_slopes.size and (tslope < clo or tslope > chi))
            if ctrl_slopes.size:
                p_raw = (np.sum(np.abs(ctrl_slopes - cmean) >= abs(tslope - cmean)) + 1) / (ctrl_slopes.size + 1)
            else:
                p_raw = float("nan")
            p_perm = perm_pvalue(pmap, tl, controls, periods, pidx, sign, eff)
            raw_p.append(p_raw)
            staged.append((tl, tslope, tend, eff, outside, p_raw, p_perm,
                           sign, cmean, csd, ctrl_endpoints))

        adj = holm([p if not np.isnan(p) else 1.0 for p in raw_p])
        perm_adj = holm([s[6] if not np.isnan(s[6]) else 1.0 for s in staged])
        for (tl, tslope, tend, eff, outside, p_raw, p_perm, sign, cmean_, csd_, cend), padj, ppadj in zip(staged, adj, perm_adj):
            interp = ("outside control band (" +
                      ("convergence-like" if eff > 0 else "divergence-like") + ")") \
                if outside else "within control band (no specific signal)"
            rows.append({"metric": metric, "target_pair": tl, "mode": "slope",
                         "target_value": tslope, "control_mean": cmean_,
                         "control_sd": csd_, "did_effect": eff,
                         "p_adj": float(padj), "p_perm": float(p_perm),
                         "p_perm_adj": float(ppadj),
                         "outside_control_band": outside,
                         "interpretation": interp})
            # endpoint (secondary)
            cend_mean = float(np.nanmean(cend)) if cend else float("nan")
            rows.append({"metric": metric, "target_pair": tl, "mode": "endpoint",
                         "target_value": tend, "control_mean": cend_mean,
                         "control_sd": float(np.nanstd(cend)) if cend else float("nan"),
                         "did_effect": (sign * tend - sign * cend_mean) if not np.isnan(tend) else float("nan"),
                         "p_adj": float("nan"), "outside_control_band": "",
                         "interpretation": "secondary (endpoint, noise-sensitive)"})

    out = pd.DataFrame(rows)
    out.to_csv(common.DIRS["effects"] / "did_effects.csv", index=False)
    common.update_run_config("07_did_effects", {
        "periods": periods, "targets": targets, "controls": controls,
        "multiplicity_method": "holm", "n_rows": len(out),
    })
    log.info("Wrote did_effects.csv (%d rows)", len(out))
    log.info("\n%s", out[out["mode"] == "slope"].to_string(index=False))


if __name__ == "__main__":
    main()
