#!/usr/bin/env python
"""Stage 10 (optional) — domain-adapt ruBERT with the MLM objective (§6, §13.9).

Continues pre-training `DeepPavlov/rubert-base-cased` on the corpus comments so
the adapted checkpoint can be fed back into stage 05
(`--model adapted --model-path <ckpt>`) and compared against base.

Self-contained PyTorch loop (no `datasets`/`accelerate` needed): dynamic-padding
batches with `DataCollatorForLanguageModeling` (15% masking), AdamW + linear
warmup. Checkpoint -> outputs/rubert_domain_adapted/.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import common  # noqa: E402


def pick_device(explicit=None):
    if explicit:
        return explicit
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class TokenizedTexts(Dataset):
    def __init__(self, encodings):
        self.encodings = encodings  # list of input_id lists

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, i):
        return {"input_ids": self.encodings[i]}


def main():
    cfg = common.load_run_config()
    mcfg = cfg["mlm"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=mcfg["base_model"])
    ap.add_argument("--corpus", default=cfg["corpus_csv"])
    ap.add_argument("--out", default=str(common.OUTPUTS / "rubert_domain_adapted"))
    ap.add_argument("--sample", type=int, default=120000,
                    help="number of comments to train on (0 = all)")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1,
                    help="gradient accumulation steps (effective batch = batch*accum)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=4000,
                    help="cap optimizer steps (0 = no cap)")
    ap.add_argument("--freeze-layers", type=int, default=8,
                    help="freeze embeddings + this many bottom encoder layers "
                         "(train only the top layers + MLM head; saves memory)")
    ap.add_argument("--grad-checkpoint", action="store_true", default=True)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--mlm-prob", type=float, default=0.15)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    log = common.get_logger("10_train_rubert_mlm")
    common.ensure_dirs()
    seed = args.seed if args.seed is not None else cfg["seed"]
    torch.manual_seed(seed)
    device = pick_device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import (AutoModelForMaskedLM, AutoTokenizer,
                              DataCollatorForLanguageModeling,
                              get_linear_schedule_with_warmup)

    log.info("Loading base %s on %s", args.base_model, device)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForMaskedLM.from_pretrained(args.base_model).to(device)
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    # Freeze embeddings + the bottom N encoder layers; train only the top layers
    # and the MLM head. Lightweight domain adaptation that fits constrained GPUs.
    nf = args.freeze_layers
    if nf > 0:
        for p in model.bert.embeddings.parameters():
            p.requires_grad = False
        layers = model.bert.encoder.layer
        for li in range(min(nf, len(layers))):
            for p in layers[li].parameters():
                p.requires_grad = False
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in model.parameters())
    log.info("Trainable params: %.1fM / %.1fM (froze embeddings + %d layers)",
             n_train / 1e6, n_tot / 1e6, nf)

    corpus_path = common.resolve_path(args.corpus)
    df = pd.read_csv(corpus_path, usecols=["text"], dtype=str, keep_default_na=False)
    texts = df["text"].tolist()
    if args.sample and args.sample < len(texts):
        import random
        random.Random(seed).shuffle(texts)
        texts = texts[:args.sample]
    log.info("Tokenizing %d comments (max_len=%d)...", len(texts), args.max_len)

    encodings = []
    for t in tqdm(texts, desc="tokenize", leave=False):
        ids = tok(t, truncation=True, max_length=args.max_len)["input_ids"]
        if len(ids) >= 8:  # skip near-empty sequences
            encodings.append(ids)
    log.info("Usable sequences: %d", len(encodings))

    collator = DataCollatorForLanguageModeling(
        tokenizer=tok, mlm=True, mlm_probability=args.mlm_prob)
    loader = DataLoader(TokenizedTexts(encodings), batch_size=args.batch_size,
                        shuffle=True, collate_fn=collator)

    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(
        optim, int(total_steps * args.warmup_ratio), total_steps)

    log.info("Training: %d total steps (%d/epoch x %d epochs, capped)",
             total_steps, steps_per_epoch, args.epochs)
    is_mps = device == "mps"
    accum = max(1, args.grad_accum)
    model.train()
    step = 0          # optimizer steps
    micro = 0         # micro-batches
    running = 0.0
    t0 = time.time()
    stop = False
    optim.zero_grad()
    for epoch in range(args.epochs):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / accum
            loss.backward()
            running += out.loss.item()
            micro += 1
            if micro % accum != 0:
                continue
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if is_mps and step % 50 == 0:
                torch.mps.empty_cache()
            if step % 100 == 0:
                avg = running / (100 * accum)
                ppl = math.exp(avg) if avg < 20 else float("inf")
                log.info("step %d/%d loss=%.4f ppl=%.2f (%.1fs)",
                         step, total_steps, avg, ppl, time.time() - t0)
                running = 0.0
            if args.max_steps and step >= args.max_steps:
                stop = True
                break
        if stop:
            break

    log.info("Saving adapted checkpoint -> %s", out_dir)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    common.update_run_config("10_train_rubert_mlm", {
        "base_model": args.base_model, "out": str(out_dir), "device": device,
        "sample": args.sample, "n_sequences": len(encodings),
        "max_len": args.max_len, "batch_size": args.batch_size,
        "epochs": args.epochs, "steps_trained": step, "lr": args.lr,
        "grad_accum": accum, "freeze_layers": args.freeze_layers,
        "grad_checkpoint": bool(args.grad_checkpoint),
        "mlm_prob": args.mlm_prob, "seed": seed,
    })
    log.info("Done (%d steps, %.1fs).", step, time.time() - t0)


if __name__ == "__main__":
    main()
