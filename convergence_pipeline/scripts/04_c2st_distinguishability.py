#!/usr/bin/env python
"""Stage 04 — C2ST distinguishability, group-aware, two channels (§5).

For each (pair, period): can a classifier tell A's masked contexts from B's?
  - balance to min(n_a, n_b) (capped) without splitting groups across classes
  - GroupKFold CV by group_value (no video leaks between train/test)
  - embed channel: PCA->50 fit on TRAIN only (Pipeline) + L2 LogReg
  - ngram channel: tf-idf(1-2) fit on TRAIN only + LogReg (interpretable backup)
  - cluster bootstrap (resample groups) -> acc/D sd
  - permutation null (shuffle labels) -> acc_null_mean, acc_null_hi(95p), p_perm
  - D = 2*(acc - 0.5); "D>0" is asserted only vs the permutation null, not vs 0.5

Output: outputs/c2st/c2st_results.csv
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import common  # noqa: E402
from utils.grouping import (boot_ci, cluster_bootstrap_indices,  # noqa: E402
                            grouped_downsample, group_kfold_splits)

warnings.filterwarnings("ignore")


def make_embed_pipeline(pca_dim, seed, clf_kind):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    if clf_kind == "linsvm":
        clf = LinearSVC()
    else:
        clf = LogisticRegression(max_iter=2000, C=1.0)
    return Pipeline([
        ("pca", PCA(n_components=pca_dim, svd_solver="randomized", random_state=seed)),
        ("sc", StandardScaler()),
        ("clf", clf),
    ])


def make_ngram_pipeline(cfg, seed):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    c = cfg["c2st"]
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=tuple(c["ngram_range"]),
                                  max_features=c["ngram_max_features"],
                                  min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000, C=1.0)),
    ])


def make_clf(clf_kind):
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    return LinearSVC() if clf_kind == "linsvm" else LogisticRegression(max_iter=2000, C=1.0)


def make_embed_transformer(pca_dim, seed):
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([
        ("pca", PCA(n_components=pca_dim, svd_solver="randomized", random_state=seed)),
        ("sc", StandardScaler()),
    ])


def make_ngram_transformer(cfg):
    from sklearn.feature_extraction.text import TfidfVectorizer
    c = cfg["c2st"]
    return TfidfVectorizer(ngram_range=tuple(c["ngram_range"]),
                           max_features=c["ngram_max_features"],
                           min_df=2, sublinear_tf=True)


def cv_accuracy(make_pipe, X, y, groups, n_splits):
    """Pooled out-of-fold accuracy and AUC under GroupKFold (full refit; used by
    the cluster bootstrap, where rows change each replicate)."""
    from sklearn.metrics import roc_auc_score
    y_true, y_pred, y_score = [], [], []
    for tr, te in group_kfold_splits(X, y, groups, n_splits):
        pipe = make_pipe()
        Xtr = X[tr] if not isinstance(X, list) else [X[i] for i in tr]
        Xte = X[te] if not isinstance(X, list) else [X[i] for i in te]
        pipe.fit(Xtr, y[tr])
        pred = pipe.predict(Xte)
        y_true.append(y[te]); y_pred.append(pred)
        if hasattr(pipe, "predict_proba"):
            try:
                y_score.append(pipe.predict_proba(Xte)[:, 1])
            except Exception:
                y_score.append(None)
        else:
            y_score.append(None)
    yt = np.concatenate(y_true); yp = np.concatenate(y_pred)
    acc = float((yt == yp).mean())
    auc = float("nan")
    if all(s is not None for s in y_score) and len(set(yt)) == 2:
        try:
            auc = float(roc_auc_score(yt, np.concatenate(y_score)))
        except Exception:
            auc = float("nan")
    return acc, auc


def precompute_folds(make_transformer, make_clf, X, y, groups, n_splits):
    """Fit the feature transform (PCA / tf-idf) on TRAIN once per fold and cache
    transformed train/test. The transform is unsupervised, so it is independent
    of the labels and can be reused across all permutations and the point
    estimate — only the classifier is refit per label vector. Satisfies §11.5
    (PCA fit on train only) while making the n_perm>=200 null cheap.

    Returns (folds, clf_cv) where clf_cv(label_vec) -> (acc, auc)."""
    from sklearn.metrics import roc_auc_score
    folds = []
    for tr, te in group_kfold_splits(X, y, groups, n_splits):
        tf = make_transformer()
        Xtr = X[tr] if not isinstance(X, list) else [X[i] for i in tr]
        Xte = X[te] if not isinstance(X, list) else [X[i] for i in te]
        if hasattr(tf, "named_steps") and "pca" in tf.named_steps:
            pca = tf.named_steps["pca"]
            n_features = Xtr.shape[1] if hasattr(Xtr, "shape") and len(Xtr.shape) > 1 else 1
            pca.n_components = max(1, min(int(pca.n_components), len(tr) - 1, n_features))
        Ztr = tf.fit_transform(Xtr)
        Zte = tf.transform(Xte)
        folds.append((Ztr, Zte, tr, te))

    def clf_cv(label_vec):
        yt_all, yp_all, ys_all = [], [], []
        ok_score = True
        for Ztr, Zte, tr, te in folds:
            clf = make_clf()
            clf.fit(Ztr, label_vec[tr])
            yp_all.append(clf.predict(Zte))
            yt_all.append(label_vec[te])
            if hasattr(clf, "predict_proba"):
                ys_all.append(clf.predict_proba(Zte)[:, 1])
            else:
                ok_score = False
        yt = np.concatenate(yt_all); yp = np.concatenate(yp_all)
        acc = float((yt == yp).mean())
        auc = float("nan")
        if ok_score and len(set(yt)) == 2:
            try:
                auc = float(roc_auc_score(yt, np.concatenate(ys_all)))
            except Exception:
                auc = float("nan")
        return acc, auc

    return folds, clf_cv


def run_channel(channel, df, cfg, seed, n_boot, n_perm, embeddings=None):
    """df has columns: label(0/1), group_value, and either embed rows via index
    (embeddings provided + df['emb_row']) or 'text'. Returns metrics dict."""
    c = cfg["c2st"]
    n_splits = c["n_splits"]
    groups = df["group_value"].values
    y = df["label"].values.astype(int)

    clf_kind = c["classifier"]
    if channel == "embed":
        X = embeddings[df["emb_row"].values]
        make_tf = lambda: make_embed_transformer(  # noqa: E731
            min(c["pca_components"], X.shape[1]), seed)
        make_pipe = lambda: make_embed_pipeline(  # noqa: E731
            min(c["pca_components"], X.shape[1]), seed, clf_kind)
    else:
        X = df["text"].tolist()
        make_tf = lambda: make_ngram_transformer(cfg)  # noqa: E731
        make_pipe = lambda: make_ngram_pipeline(cfg, seed)  # noqa: E731

    # point estimate + permutation reuse cached per-fold transforms (label-free)
    _, clf_cv = precompute_folds(make_tf, lambda: make_clf(clf_kind),
                                 X, y, groups, n_splits)
    acc, auc = clf_cv(y)
    D = 2 * (acc - 0.5)

    # cluster bootstrap (resample groups -> rows change, so full refit) -> sd
    boot_acc, boot_auc = [], []
    for rows in cluster_bootstrap_indices(groups, seed, n_boot):
        yb = y[rows]
        if len(set(yb)) < 2:
            continue
        Xb = X[rows] if channel == "embed" else [X[i] for i in rows]
        gb = groups[rows]
        if len(np.unique(gb)) < 2:
            continue
        try:
            a, u = cv_accuracy(make_pipe, Xb, yb, gb, n_splits)
            boot_acc.append(a); boot_auc.append(u)
        except Exception:
            continue
    acc_sd = float(np.std(boot_acc)) if boot_acc else float("nan")
    D_sd = 2 * acc_sd
    auc_sd = float(np.nanstd(boot_auc)) if boot_auc else float("nan")

    # permutation null (shuffle labels; transforms cached, only LogReg refits)
    rng = np.random.default_rng(seed + 1)
    null_acc = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        if len(set(yp)) < 2:
            continue
        try:
            a, _ = clf_cv(yp)
            null_acc.append(a)
        except Exception:
            continue
    null_acc = np.array(null_acc) if null_acc else np.array([0.5])
    acc_null_mean = float(null_acc.mean())
    acc_null_hi = float(np.percentile(null_acc, 95))
    p_perm = float((np.sum(null_acc >= acc) + 1) / (len(null_acc) + 1))

    return {
        "channel": channel, "acc_mean": acc, "acc_sd": acc_sd,
        "auc_mean": auc, "auc_sd": auc_sd, "D_mean": D, "D_sd": D_sd,
        "acc_null_mean": acc_null_mean, "acc_null_hi": acc_null_hi,
        "p_perm": p_perm, "n_groups": int(len(np.unique(groups))),
    }


def main():
    cfg = common.load_run_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=cfg["c2st"]["n_boot"])
    ap.add_argument("--n-perm", type=int, default=cfg["c2st"]["n_perm"])
    ap.add_argument("--max-per-class", type=int, default=1500)
    ap.add_argument("--pca-components", type=int, default=0,
                    help="override cfg c2st.pca_components (sensitivity grid)")
    ap.add_argument("--no-ngram", action="store_true")
    ap.add_argument("--pairs", default="", help="comma list a:b to restrict (smoke)")
    ap.add_argument("--exclude-enum", action="store_true",
                    help="drop enum_like occurrences (enumeration-frame robustness "
                         "check; removes list/co-mention contexts before C2ST)")
    args = ap.parse_args()

    if args.pca_components:
        cfg["c2st"]["pca_components"] = args.pca_components

    log = common.get_logger("04_c2st_distinguishability")
    common.ensure_dirs()
    seed = cfg["seed"]
    emb = np.load(common.DIRS["embeddings"] / "context_embeddings.npy")
    idx = pd.read_csv(common.DIRS["embeddings"] / "embedding_index.csv", dtype=str)
    idx["emb_row"] = np.arange(len(idx))
    occ = pd.read_csv(common.DIRS["occurrences"] / "category_occurrences.csv",
                      dtype=str, keep_default_na=False)
    text_map = dict(zip(occ["occ_id"], occ["local_context_masked"]))
    idx["text"] = idx["occ_id"].map(text_map).fillna("")

    if args.exclude_enum:
        enum_map = dict(zip(occ["occ_id"], occ["enum_like"]))
        idx["enum_like"] = idx["occ_id"].map(enum_map).fillna("False")
        n_before = len(idx)
        # emb_row was assigned before this filter, so surviving rows keep their
        # correct pointer into the .npy.
        idx = idx[idx["enum_like"] != "True"].reset_index(drop=True)
        log.info("exclude-enum: dropped %d enum_like rows (%d -> %d)",
                 n_before - len(idx), n_before, len(idx))

    periods = common.periods_from_cfg(cfg)
    min_n = cfg["min_n_c2st"]
    pairs = cfg["c2st_pairs"]
    if args.pairs:
        want = {tuple(p.split(":")) for p in args.pairs.split(",")}
        pairs = [p for p in pairs if (p[0], p[1]) in want]

    rows = []
    for term_a, term_b, role in pairs:
        for label, s, e in periods:
            da = idx[(idx.category == term_a) & (idx.period == label)]
            db = idx[(idx.category == term_b) & (idx.period == label)]
            n_a, n_b = len(da), len(db)
            if min(n_a, n_b) == 0:
                continue
            if min(n_a, n_b) < min_n:
                log.warning("n<min_n (%d,%d) for %s-%s %s -> PCA forced, proceeding",
                            n_a, n_b, term_a, term_b, label)
            # balance + cap
            pair_df = pd.concat([
                da.assign(label=0), db.assign(label=1),
            ])[["label", "group_value", "emb_row", "text"]]
            pair_df = grouped_downsample(pair_df, "label", "group_value", seed)
            # cap per class for tractability
            capped = []
            for lab, sub in pair_df.groupby("label"):
                capped.append(sub.sample(n=min(len(sub), args.max_per_class),
                                         random_state=seed))
            pair_df = pd.concat(capped).reset_index(drop=True)
            n_used = len(pair_df)

            channels = ["embed"] + ([] if args.no_ngram or not cfg["c2st"]["ngram_channel"] else ["ngram"])
            for ch in channels:
                m = run_channel(ch, pair_df, cfg, seed, args.n_boot, args.n_perm,
                                embeddings=emb)
                rows.append({
                    "period": label, "year_start": s, "year_end": e,
                    "term_a": term_a, "term_b": term_b, "role": role,
                    "n_a": n_a, "n_b": n_b, "n_used": n_used, **m,
                })
                log.info("%-12s %s %s-%s D=%.3f (null_hi=%.3f, p=%.3f) n_used=%d",
                         label, ch, term_a, term_b, m["D_mean"],
                         2 * (m["acc_null_hi"] - 0.5), m["p_perm"], n_used)

    out = pd.DataFrame(rows)
    cols = ["period", "year_start", "year_end", "term_a", "term_b", "role",
            "channel", "n_a", "n_b", "n_used", "n_groups", "acc_mean", "acc_sd",
            "auc_mean", "auc_sd", "D_mean", "D_sd", "acc_null_mean",
            "acc_null_hi", "p_perm"]
    out = out[[c for c in cols if c in out.columns]]
    out.to_csv(common.DIRS["c2st"] / "c2st_results.csv", index=False)
    common.update_run_config("04_c2st_distinguishability", {
        "n_boot": args.n_boot, "n_perm": args.n_perm,
        "max_per_class": args.max_per_class, "min_n_c2st": min_n,
        "pca_components": cfg["c2st"]["pca_components"],
        "n_splits": cfg["c2st"]["n_splits"], "classifier": cfg["c2st"]["classifier"],
        "channels": ["embed"] + ([] if args.no_ngram else ["ngram"]),
        "n_rows": len(out),
    })
    log.info("Wrote %s (%d rows)", common.DIRS["c2st"] / "c2st_results.csv", len(out))


if __name__ == "__main__":
    main()
