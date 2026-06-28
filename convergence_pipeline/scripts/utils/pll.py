"""Pseudo-log-likelihood scoring for multi-subword candidates (§6.1).

ruBERT uses WordPiece; category forms are almost all multi-token, so scoring a
single [MASK] is wrong. For a candidate tokenizing into k subwords we splice k
masks into the context and compute a length-normalized PLL: mask each subword in
turn (others visible — Salazar et al.), read its log-prob, sum, divide by k.

Caveat carried into the report: multi-mask PLL is not a true joint probability
(independence assumption); it is used only as an ordinal score (§6.1).
"""
from __future__ import annotations

import torch


class PLLScorer:
    def __init__(self, model, tokenizer, device, max_subwords: int = 6,
                 agg: str = "length"):
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.max_subwords = max_subwords
        # "length" = per-subword average (legacy); "sum" = joint word log-prob.
        # "sum" answers "how probable is this WORD in the slot" and avoids the
        # length-normalisation artefact where a multi-subword candidate with a
        # near-deterministic suffix (e.g. таджик+##ов) gets its mean pulled up by
        # averaging in a ~0 log-prob piece (see Branch C diagnostics).
        self.agg = agg
        self.mask_id = tokenizer.mask_token_id
        self.model.eval()

    def candidate_subwords(self, word: str) -> list[int]:
        """Subword ids for the candidate (no special tokens)."""
        return self.tok.encode(word, add_special_tokens=False)

    @torch.no_grad()
    def pll_norm(self, context_ids_left, context_ids_right, cand_ids) -> tuple[float, int]:
        """Length-normalized PLL of inserting ``cand_ids`` (k subwords) between the
        already-tokenized left/right context (which include [CLS]/[SEP]).

        Returns (pll_norm, k). Each of the k positions is masked in turn while the
        other k-1 candidate subwords remain visible.
        """
        k = len(cand_ids)
        if k == 0:
            return (float("nan"), 0)
        base = list(context_ids_left) + list(cand_ids) + list(context_ids_right)
        offset = len(context_ids_left)  # index of first candidate subword

        # build a batch: one row per candidate subword position, that position masked
        rows = []
        for i in range(k):
            row = list(base)
            row[offset + i] = self.mask_id
            rows.append(row)
        input_ids = torch.tensor(rows, device=self.device)
        attn = torch.ones_like(input_ids)
        logits = self.model(input_ids=input_ids, attention_mask=attn).logits
        logprobs = torch.log_softmax(logits, dim=-1)

        total = 0.0
        for i in range(k):
            total += logprobs[i, offset + i, cand_ids[i]].item()
        return ((total if self.agg == "sum" else total / k), k)
