#!/usr/bin/env python
"""Stage 02 — embed masked contexts for discovery + C2ST (§4).

Embeds ``local_context_masked`` of every occurrence (the classifier/clusterer
never sees the category word). Saves a row-aligned ``.npy`` plus an index CSV so
later stages can slice embeddings by occ_id.

Two backends, selected by ``--model`` (or forced with ``--backend``):
  * sentence-transformers (default, bge-m3) — local, free, the canonical ladder.
  * gemini (``gemini-embedding-001``) — API encoder, used for the §11 encoder-
    robustness *sensitivity check*. Vectors are cached by occ_id in a jsonl so
    reruns never re-bill rows already embedded (resumable).

To run the Gemini sensitivity variant WITHOUT touching the canonical bge-m3
outputs, redirect the whole outputs root and (optionally) cap rows per
(category, period) — C2ST never uses more than ``max_per_class`` per cell, so a
cap of 1500 reproduces the C2ST comparison at a fraction of the API cost::

  CONVERGENCE_OUTPUTS=outputs_gemini python scripts/02_embed_contexts.py \
      --model gemini-embedding-001 --max-per-cat-period 1500

Outputs:
  <outputs>/embeddings/context_embeddings.npy   (n x d, float32)
  <outputs>/embeddings/embedding_index.csv       (occ_id order + metadata)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import common  # noqa: E402


def pick_device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_dotenv() -> None:
    """Populate os.environ from a project-root .env (does not override existing)."""
    p = common.ROOT.parent / ".env"
    if not p.exists():
        p = Path(".env")
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def is_gemini(model: str) -> bool:
    return "gemini" in model.lower() or "text-embedding-00" in model.lower()


def _load_gemini_cache(path: Path) -> dict:
    cache: dict[str, list[float]] = {}
    if not path.exists():
        return cache
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                d = json.loads(line)
                cache[str(d["occ_id"])] = d["embedding"]
            except (json.JSONDecodeError, KeyError):
                continue
    return cache


def _resp_vectors(resp) -> list[list[float]]:
    embs = getattr(resp, "embeddings", None)
    if embs is None and isinstance(resp, dict):
        embs = resp.get("embeddings")
    out = []
    for item in embs:
        v = getattr(item, "values", None)
        if v is None and isinstance(item, dict):
            v = item.get("values")
        out.append(list(v))
    return out


def embed_gemini(occ_ids, texts, model, batch_size, dim, sleep, cache_path, log):
    """Embed via google-genai with an occ_id-keyed resumable cache. Returns an
    L2-normalised float32 matrix row-aligned to occ_ids."""
    from google import genai
    from google.genai import types

    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise SystemExit("Missing GEMINI_API_KEY / GOOGLE_API_KEY (.env or env)")
    client = genai.Client(api_key=key)
    ecfg = types.EmbedContentConfig(task_type="CLUSTERING", output_dimensionality=dim)

    cache = _load_gemini_cache(cache_path)
    pending = [(o, t) for o, t in zip(occ_ids, texts) if o not in cache]
    log.info("gemini: total=%d cached=%d pending=%d model=%s dim=%d",
             len(occ_ids), len(cache), len(pending), model, dim)

    with cache_path.open("a", encoding="utf-8") as fh:
        for i in range(0, len(pending), batch_size):
            batch = pending[i:i + batch_size]
            for attempt in range(5):
                try:
                    resp = client.models.embed_content(
                        model=model, contents=[t for _, t in batch], config=ecfg)
                    vecs = _resp_vectors(resp)
                    break
                except Exception as exc:  # transient API/rate errors -> backoff
                    wait = 2 ** attempt
                    log.warning("batch %d failed (%s); retry in %ds", i, exc, wait)
                    time.sleep(wait)
            else:
                raise RuntimeError(f"gemini batch {i} failed after retries")
            if len(vecs) != len(batch):
                raise RuntimeError(f"count mismatch {len(vecs)} vs {len(batch)}")
            for (o, _), v in zip(batch, vecs):
                cache[o] = v
                fh.write(json.dumps({"occ_id": o, "embedding": v,
                                     "model": model, "dim": len(v)}) + "\n")
            fh.flush()
            done = i + len(batch)
            if done % (batch_size * 10) == 0 or done == len(pending):
                log.info("  embedded %d/%d", done, len(pending))
            if sleep:
                time.sleep(sleep)

    mat = np.asarray([cache[o] for o in occ_ids], dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def main():
    cfg = common.load_run_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=cfg["embedding_model"])
    ap.add_argument("--backend", choices=["auto", "st", "gemini"], default="auto")
    ap.add_argument("--field", default=cfg.get("embedding_field", "local_context_masked"))
    ap.add_argument("--batch-size", type=int, default=cfg.get("embedding_batch_size", 32))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--categories", default="",
                    help="comma list to restrict embedded categories (cost control)")
    ap.add_argument("--max-per-cat-period", type=int, default=0,
                    help="cap rows per (category, period); 0=all. C2ST never uses "
                         "more than max_per_class per cell, so 1500 reproduces it.")
    ap.add_argument("--gemini-dim", type=int, default=3072)
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()

    backend = args.backend
    if backend == "auto":
        backend = "gemini" if is_gemini(args.model) else "st"

    log = common.get_logger("02_embed_contexts")
    common.ensure_dirs()
    occ_path = common.DIRS["occurrences"] / "category_occurrences.csv"
    df = pd.read_csv(occ_path, dtype=str, keep_default_na=False)

    if args.categories:
        keep = {c.strip() for c in args.categories.split(",") if c.strip()}
        df = df[df["category"].isin(keep)]
    if args.max_per_cat_period:
        parts = [g.sample(n=min(len(g), args.max_per_cat_period),
                          random_state=cfg["seed"])
                 for _, g in df.groupby(["category", "period"])]
        df = pd.concat(parts).reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    df = df.reset_index(drop=True)

    texts = df[args.field].fillna("").tolist()
    # E5 family wants a prefix; bge-m3 / gemini do not.
    if backend == "st" and "e5" in args.model.lower():
        texts = [f"query: {t}" for t in texts]

    if backend == "gemini":
        load_dotenv()
        cache_path = common.DIRS["embeddings"] / "gemini_cache.jsonl"
        log.info("Backend=gemini | %d contexts (field=%s) -> %s",
                 len(texts), args.field, common.OUTPUTS)
        emb = embed_gemini(df["occ_id"].tolist(), texts, args.model,
                           args.batch_size, args.gemini_dim, args.sleep,
                           cache_path, log)
        device = "api"
    else:
        device = args.device or pick_device()
        log.info("Backend=st | loading %s on %s | %d contexts (field=%s)",
                 args.model, device, len(texts), args.field)
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(args.model, device=device)
        emb = model.encode(
            texts, batch_size=args.batch_size, show_progress_bar=True,
            convert_to_numpy=True, normalize_embeddings=True,
        ).astype(np.float32)

    np.save(common.DIRS["embeddings"] / "context_embeddings.npy", emb)
    idx = df[["occ_id", "doc_id", "category", "role", "period", "year",
              "group_value", "source_type"]].copy()
    idx.to_csv(common.DIRS["embeddings"] / "embedding_index.csv", index=False)

    log.info("Saved embeddings %s", emb.shape)
    common.update_run_config("02_embed_contexts", {
        "model": args.model, "backend": backend, "device": device,
        "field": args.field, "n": int(emb.shape[0]), "dim": int(emb.shape[1]),
        "normalized": True, "limit": args.limit,
        "categories": args.categories or "all",
        "max_per_cat_period": args.max_per_cat_period,
    })


if __name__ == "__main__":
    main()
