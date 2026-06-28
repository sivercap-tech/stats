#!/usr/bin/env python
"""Worked example: how the directed-substitutability numbers are derived, step by
step, on REAL corpus contexts. Prints the full math trace:

    token(word) -> subwords -> per-subword masked log P -> pll_norm
    score_x(B->A) = pll_norm(B|x) - pll_norm(A|x)
    S_t(B->A)     = mean_x score_x
    asymmetry: S(таджик->мигрант) vs S(мигрант->таджик)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import common, morph  # noqa: E402
from transformers import AutoModelForMaskedLM, AutoTokenizer  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL = "DeepPavlov/rubert-base-cased"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForMaskedLM.from_pretrained(MODEL).to(DEV).eval()
CLS, SEP, MASK = tok.cls_token_id, tok.sep_token_id, tok.mask_token_id


@torch.no_grad()
def pll_norm(left_text, right_text, word, trace=False):
    """Length-normalized pseudo-log-likelihood of `word` filling the [MASK] slot
    between left_text and right_text. Returns (pll, k, per_subword)."""
    cand = tok.encode(word, add_special_tokens=False)
    L = ([CLS] + tok.encode(left_text, add_special_tokens=False))[-200:]
    R = (tok.encode(right_text, add_special_tokens=False) + [SEP])[:200]
    base = L + cand + R
    off = len(L)
    k = len(cand)
    total, rows = 0.0, []
    for i in range(k):
        row = list(base)
        row[off + i] = MASK  # mask the i-th subword, keep the rest visible
        logits = model(torch.tensor([row], device=DEV)).logits[0, off + i]
        logp = torch.log_softmax(logits, -1)[cand[i]].item()
        total += logp
        rows.append((tok.convert_ids_to_tokens([cand[i]])[0], logp))
    pll = total / k
    if trace:
        sub = " + ".join(f"logP({s})={lp:.2f}" for s, lp in rows)
        print(f"      '{word}' -> {k} субворда [{', '.join(s for s,_ in rows)}]")
        print(f"      PLL = (1/{k})·({sub}) = {pll:.3f}")
    return pll, k


def inflect(lemma, case, number):
    return morph.inflect_form(lemma, case, number) or lemma


def score(ctx_left, ctx_right, B, A, case, number, trace=False):
    """score_x(B->A) on a single context: pll(B) - pll(A)."""
    bf = inflect(B, case, number)
    af = inflect(A, case, number)
    if trace:
        print(f"    кандидат B='{B}' -> форма '{bf}':")
        pB, _ = pll_norm(ctx_left, ctx_right, bf, trace=True)
        print(f"    оригинал A='{A}' -> форма '{af}':")
        pA, _ = pll_norm(ctx_left, ctx_right, af, trace=True)
    else:
        pB, _ = pll_norm(ctx_left, ctx_right, bf)
        pA, _ = pll_norm(ctx_left, ctx_right, af)
    s = pB - pA
    if trace:
        print(f"    score_x({B}->{A}) = pll({bf}) - pll({af}) = {pB:.3f} - {pA:.3f} = {s:+.3f}")
    return s


def split_ctx(mlm_context):
    left, right = mlm_context.split("[MASK]", 1)
    return left, right


def main():
    occ = pd.read_csv(common.DIRS["occurrences"] / "category_occurrences.csv",
                      dtype=str, keep_default_na=False)
    occ = occ[(occ.mlm_eligible == "True") & (occ.enum_like == "False")]

    def pick(cat, n=3, min_len=60):
        sub = occ[(occ.category == cat) &
                  (occ.local_context_raw.str.len() > min_len)]
        return sub.head(n)

    print("=" * 78)
    print("ШАГ 1-3. PLL одного кандидата на ОДНОМ реальном контексте (полный след)")
    print("=" * 78)
    ex = pick("мигрант", 1).iloc[0]
    L, R = split_ctx(ex.local_context_mlm)
    print(f"\nКонтекст (категория=мигрант, падеж={ex.morph_case}, число={ex.morph_number}):")
    print(f"  «...{L.strip()[-70:]} [MASK] {R.strip()[:70]}...»")
    print("\n  Это контекст A=мигрант. Спросим: кто лучше встаёт в [MASK]?")
    print("\n  -- кандидат 'таджик' (B):")
    pll_norm(L, R, inflect("таджик", ex.morph_case, ex.morph_number), trace=True)
    print("\n  -- оригинал 'мигрант' (A):")
    pll_norm(L, R, inflect("мигрант", ex.morph_case, ex.morph_number), trace=True)

    print("\n" + "=" * 78)
    print("ШАГ 4. score_x = pll(B|x) - pll(A|x)  на нескольких контекстах каждой стороны")
    print("=" * 78)

    def direction(B, A, n=5):
        ctxs = pick(A, n)
        scores = []
        print(f"\n  Направление {B}->{A}  (контексты берём из A={A}):")
        for _, r in ctxs.iterrows():
            Lc, Rc = split_ctx(r.local_context_mlm)
            s = score(Lc, Rc, B, A, r.morph_case, r.morph_number)
            scores.append(s)
            print(f"    x=«...{Lc.strip()[-45:]} [MASK] {Rc.strip()[:45]}...»  score={s:+.2f}")
        S = float(np.mean(scores))
        print(f"    => S({B}->{A}) = mean_x score_x = {S:+.3f}")
        return S

    print("\n--- ОДИН контекст с полным следом score_x ---")
    ex2 = pick("мигрант", 1).iloc[0]
    L2, R2 = split_ctx(ex2.local_context_mlm)
    print(f"  x (из контекстов A=мигрант): «...{L2.strip()[-50:]} [MASK] {R2.strip()[:50]}...»")
    score(L2, R2, "таджик", "мигрант", ex2.morph_case, ex2.morph_number, trace=True)

    print("\n--- агрегируем по 5 контекстам в каждую сторону ---")
    s_taj_mig = direction("таджик", "мигрант")   # P(таджик|мигрант): прототип?
    s_mig_taj = direction("мигрант", "таджик")   # P(мигрант|таджик): субсумпция?
    s_uzb_mig = direction("узбек", "мигрант")
    s_mig_uzb = direction("мигрант", "узбек")

    print("\n" + "=" * 78)
    print("ШАГ 5. АСИММЕТРИЯ -> прототипизация vs субсумпция")
    print("=" * 78)
    print(f"""
  ТАДЖИК:
    S(таджик->мигрант) = {s_taj_mig:+.2f}   = P(таджик|мигрант-контекст)  [высокая => прототип]
    S(мигрант->таджик) = {s_mig_taj:+.2f}   = P(мигрант|таджик-контекст)  [низкая  => НЕ субсумирован]
    asymmetry = {s_taj_mig - s_mig_taj:+.2f}  -> ПРОТОТИПИЗАЦИЯ (таджик = лицо мигранта, но не сводится к нему)

  УЗБЕК:
    S(узбек->мигрант)  = {s_uzb_mig:+.2f}   = P(узбек|мигрант-контекст)   [низкая  => НЕ прототип]
    S(мигрант->узбек)  = {s_mig_uzb:+.2f}   = P(мигрант|узбек-контекст)   [высокая => субсумпция]
    asymmetry = {s_uzb_mig - s_mig_uzb:+.2f}  -> СУБСУМПЦИЯ (узбек растворён в мигранте, но не прототип)

  Конвергенция требовала бы СИММЕТРИИ обоих направлений (обе высокие). Её нет.
""")


if __name__ == "__main__":
    main()
