"""Group-aware machinery (§0, §11.3): group-key selection, GroupKFold,
balanced group-aware downsampling, and cluster bootstrap by group.

Observations (occurrences) are nested in comments/videos/channels and are NOT
independent, so every CV split and every bootstrap resamples GROUPS, not rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def select_group_key(columns, priority, logger=None) -> str:
    """Pick the first available column from ``priority`` (§0)."""
    for col in priority:
        if col in columns:
            return col
    fallback = priority[-1]
    if logger:
        logger.warning("No grouping column from %s present; falling back to %s",
                       priority, fallback)
    return fallback


def grouped_downsample(df: pd.DataFrame, label_col: str, group_col: str,
                       seed: int) -> pd.DataFrame:
    """Balance two classes to min(n_a, n_b) at the OCCURRENCE level while keeping
    group membership intact (we never split a group across the class boundary —
    a group already belongs to one class because it carries one category's
    occurrences; balancing only trims occurrences within each class) (§5.2)."""
    rng = np.random.default_rng(seed)
    counts = df[label_col].value_counts()
    n = int(counts.min())
    parts = []
    for lab, sub in df.groupby(label_col, sort=False):
        if len(sub) > n:
            idx = rng.choice(sub.index.values, size=n, replace=False)
            sub = sub.loc[idx]
        parts.append(sub)
    return pd.concat(parts).sample(frac=1.0, random_state=seed)


def group_kfold_splits(X, y, groups, n_splits: int):
    """Yield (train_idx, test_idx) with no group shared across folds.
    n_splits is clamped to the number of distinct groups."""
    n_groups = len(np.unique(groups))
    k = max(2, min(n_splits, n_groups))
    gkf = GroupKFold(n_splits=k)
    yield from gkf.split(X, y, groups)


def cluster_bootstrap_indices(groups, seed: int, n_boot: int):
    """Yield arrays of row indices for each bootstrap replicate, resampling
    GROUPS with replacement (cluster bootstrap by group_key) (§3, §5.6)."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    # precompute row indices per group
    by_group = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([by_group[g] for g in sampled])
        yield rows


def boot_ci(values, lo=2.5, hi=97.5):
    """Percentile CI from a list/array of bootstrap statistics."""
    arr = np.asarray([v for v in values if v is not None and not np.isnan(v)],
                     dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    return float(np.percentile(arr, lo)), float(np.percentile(arr, hi))
