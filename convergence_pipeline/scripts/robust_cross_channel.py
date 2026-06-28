#!/usr/bin/env python
"""Cross-channel robustness for C2ST (§11). platform/source_type are constant
(youtube/comment), so the meaningful "cross-source" axis is the CHANNEL: split
the 370 channels into two halves and check that target distinguishability D and
its flat-over-time pattern survive in each half (i.e. the verdict is not driven
by a few channels). Embed-channel point estimate only (GroupKFold by video_id).

Run AFTER the canonical recompute. Output: outputs/effects/cross_channel_c2st.csv
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import common  # noqa: E402
from utils.grouping import grouped_downsample, group_kfold_splits  # noqa: E402


def cv_D(X, y, groups, seed, pca_dim=50, n_splits=5):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    yt, yp = [], []
    for tr, te in group_kfold_splits(X, y, groups, n_splits):
        d = max(1, min(pca_dim, len(tr) - 1, X.shape[1]))
        pipe = Pipeline([("pca", PCA(n_components=d, svd_solver="randomized",
                                     random_state=seed)),
                         ("sc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=2000))])
        pipe.fit(X[tr], y[tr]); yp.append(pipe.predict(X[te])); yt.append(y[te])
    yt, yp = np.concatenate(yt), np.concatenate(yp)
    return 2 * ((yt == yp).mean() - 0.5)


def main():
    cfg = common.load_run_config()
    seed = cfg["seed"]
    log = common.get_logger("robust_cross_channel")
    emb = np.load(common.DIRS["embeddings"] / "context_embeddings.npy")
    idx = pd.read_csv(common.DIRS["embeddings"] / "embedding_index.csv", dtype=str)
    idx["row"] = np.arange(len(idx))

    # map video_id (group_value) -> channel_id from the corpus
    corpus = pd.read_csv(common.resolve_path(cfg["corpus_csv"]),
                         usecols=["video_id", "channel_id"]).drop_duplicates("video_id")
    v2c = dict(zip(corpus.video_id.astype(str), corpus.channel_id.astype(str)))
    idx["channel"] = idx["group_value"].map(v2c).fillna("NA")

    # deterministic split of channels into two halves
    chans = sorted(idx["channel"].unique())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(chans))
    half = set(np.array(chans)[perm[: len(chans) // 2]])
    idx["split"] = np.where(idx["channel"].isin(half), "A", "B")
    log.info("channels=%d  splitA=%d rows  splitB=%d rows", len(chans),
             (idx.split == "A").sum(), (idx.split == "B").sum())

    periods = common.periods_from_cfg(cfg)
    targets = [("мигрант", t) for t in ["таджик", "узбек", "казах"]]
    rows = []
    for split in ["A", "B"]:
        sub = idx[idx.split == split]
        for a, b in targets:
            for label, s, e in periods:
                da = sub[(sub.category == a) & (sub.period == label)]
                db = sub[(sub.category == b) & (sub.period == label)]
                if min(len(da), len(db)) < 60:
                    continue
                pair = pd.concat([da.assign(y=0), db.assign(y=1)])[["y", "group_value", "row"]]
                pair = grouped_downsample(pair, "y", "group_value", seed)
                capped = pd.concat([g.sample(n=min(len(g), 1500), random_state=seed)
                                    for _, g in pair.groupby("y")]).reset_index(drop=True)
                X = emb[capped["row"].values]
                D = cv_D(X, capped["y"].values.astype(int),
                         capped["group_value"].values, seed)
                rows.append({"split": split, "term_b": b, "period": label,
                             "n_used": len(capped), "D": round(float(D), 3)})
                log.info("split %s %s %s D=%.3f n=%d", split, b, label, D, len(capped))

    out = pd.DataFrame(rows)
    out.to_csv(common.DIRS["effects"] / "cross_channel_c2st.csv", index=False)
    # correlation of D between the two halves on matched (term,period) cells
    piv = out.pivot_table(index=["term_b", "period"], columns="split", values="D").dropna()
    if len(piv) > 2:
        r = float(np.corrcoef(piv["A"], piv["B"])[0, 1])
        log.info("D correlation between channel halves A vs B: r=%.3f (n=%d cells)", r, len(piv))
    log.info("wrote cross_channel_c2st.csv (%d rows)", len(out))


if __name__ == "__main__":
    main()
