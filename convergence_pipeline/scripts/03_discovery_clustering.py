#!/usr/bin/env python
"""Stage 03 — discovery clustering of usage regimes (§4).

NOT a convergence proof — interpretive usage regimes. Reduces the masked-context
embeddings (PCA->50 for tractability), clusters with HDBSCAN (primary) or KMeans,
and profiles each cluster: size, top terms/bigrams, category mix, year mix,
examples.

Outputs: discovery/clusters.csv, cluster_summary.csv, cluster_examples.csv,
         cluster_top_terms.csv
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import common  # noqa: E402

WORD_RE = re.compile(r"[а-яё]+", re.IGNORECASE)
RU_STOP = set("""и в во не что он на я с со как а то все она так его но да ты к у же вы за бы
по только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или
ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть
надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот
того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем
всех никогда можно при наконец два об другой хоть после над больше тот через эти нас про всего них
какая много разве три эту моя впрочем хорошо свою этой перец наш свой ну также это target mask
""".split())


def top_terms(texts, n=15, ngram=1):
    cnt = Counter()
    for t in texts:
        toks = [w.lower() for w in WORD_RE.findall(t) if w.lower() not in RU_STOP and len(w) > 2]
        if ngram == 1:
            cnt.update(toks)
        else:
            cnt.update(" ".join(p) for p in zip(toks, toks[1:]))
    return [w for w, _ in cnt.most_common(n)]


def main():
    cfg = common.load_run_config()
    cl = cfg["clustering"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default=cl["method"], choices=["hdbscan", "kmeans"])
    ap.add_argument("--pca", type=int, default=50)
    ap.add_argument("--min-cluster-size", type=int, default=cl["hdbscan_min_cluster_size"])
    ap.add_argument("--min-samples", type=int, default=cl["hdbscan_min_samples"])
    ap.add_argument("--k", type=int, default=cl["kmeans_k"])
    args = ap.parse_args()

    log = common.get_logger("03_discovery_clustering")
    common.ensure_dirs()
    emb = np.load(common.DIRS["embeddings"] / "context_embeddings.npy")
    idx = pd.read_csv(common.DIRS["embeddings"] / "embedding_index.csv", dtype=str)
    occ = pd.read_csv(common.DIRS["occurrences"] / "category_occurrences.csv",
                      dtype=str, keep_default_na=False)
    ctx = dict(zip(occ["occ_id"], occ["local_context_masked"]))
    idx["text"] = idx["occ_id"].map(ctx).fillna("")

    from sklearn.decomposition import PCA
    d = min(args.pca, emb.shape[1], emb.shape[0])
    Xr = PCA(n_components=d, random_state=cfg["seed"]).fit_transform(emb)
    log.info("Reduced %s -> %s for clustering (%s)", emb.shape, Xr.shape, args.method)

    if args.method == "hdbscan":
        import hdbscan
        labels = hdbscan.HDBSCAN(
            min_cluster_size=args.min_cluster_size,
            min_samples=args.min_samples, metric="euclidean",
            core_dist_n_jobs=-1,
        ).fit_predict(Xr)
    else:
        from sklearn.cluster import MiniBatchKMeans
        labels = MiniBatchKMeans(n_clusters=args.k, random_state=cfg["seed"],
                                 n_init=10, batch_size=4096).fit_predict(Xr)

    idx["cluster_id"] = labels
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())
    log.info("clusters=%d noise=%d", n_clusters, n_noise)

    idx[["occ_id", "cluster_id", "category", "period", "year"]].to_csv(
        common.DIRS["discovery"] / "clusters.csv", index=False)

    summ_rows, ex_rows, term_rows = [], [], []
    for cid, sub in idx.groupby("cluster_id"):
        texts = sub["text"].tolist()
        terms = top_terms(texts, 15, 1)
        bigrams = top_terms(texts, 12, 2)
        cat_mix = sub["category"].value_counts(normalize=True).round(3).to_dict()
        year_mix = sub["year"].value_counts().sort_index().to_dict()
        summ_rows.append({
            "cluster_id": int(cid), "n": len(sub),
            "is_noise": cid == -1,
            "top_terms": ", ".join(terms),
            "top_bigrams": ", ".join(bigrams),
            "top_categories": ", ".join(f"{k}:{v}" for k, v in
                                        sorted(cat_mix.items(), key=lambda x: -x[1])[:6]),
            "year_distribution": str(year_mix),
        })
        term_rows.append({"cluster_id": int(cid), "top_terms": ", ".join(terms),
                          "top_bigrams": ", ".join(bigrams)})
        for _, row in sub.head(20).iterrows():
            ex_rows.append({"cluster_id": int(cid), "occ_id": row["occ_id"],
                            "category": row["category"], "period": row["period"],
                            "text": row["text"][:300]})

    pd.DataFrame(summ_rows).sort_values("n", ascending=False).to_csv(
        common.DIRS["discovery"] / "cluster_summary.csv", index=False)
    pd.DataFrame(ex_rows).to_csv(
        common.DIRS["discovery"] / "cluster_examples.csv", index=False)
    pd.DataFrame(term_rows).to_csv(
        common.DIRS["discovery"] / "cluster_top_terms.csv", index=False)

    common.update_run_config("03_discovery_clustering", {
        "method": args.method, "pca": d, "n_clusters": n_clusters,
        "n_noise": n_noise,
        "min_cluster_size": args.min_cluster_size, "min_samples": args.min_samples,
        "k": args.k if args.method == "kmeans" else None,
    })
    log.info("Wrote discovery outputs.")


if __name__ == "__main__":
    main()
