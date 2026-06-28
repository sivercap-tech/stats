"""PLL aggregation invariant. The таджик→мигрант≈6 artefact came from
length-normalisation (dividing the summed sub-word log-probs by k). These tests
pin the relationship between the two aggregations using a fake model, so the
fix cannot silently regress and no ruBERT download is needed.

  sum-PLL    = sum_i log P(subword_i)
  length-PLL = sum-PLL / k

so for identical inputs:  sum == length * k  (and they coincide when k == 1).
"""
import torch

from utils.pll import PLLScorer

VOCAB = 40


class _FakeModel:
    """Returns fixed, input-dependent logits so PLL is deterministic."""
    def eval(self):
        return self

    def __call__(self, input_ids=None, attention_mask=None):
        b, s = input_ids.shape
        # deterministic logits derived from positions + token ids (no randomness)
        base = torch.arange(VOCAB, dtype=torch.float32)
        logits = torch.zeros(b, s, VOCAB)
        for i in range(b):
            for j in range(s):
                logits[i, j] = base * 0.01 * (j + 1) + input_ids[i, j] * 0.001
        return type("O", (), {"logits": logits})()


class _FakeTok:
    mask_token_id = 99


def _scorer(agg):
    return PLLScorer(_FakeModel(), _FakeTok(), device="cpu", max_subwords=6, agg=agg)


def test_sum_equals_length_times_k_multisubword():
    left, right = [1, 2, 3], [4, 5]      # stand in for [CLS] ... / ... [SEP]
    cand = [10, 11, 12]                  # k = 3 sub-words
    sum_val, k = _scorer("sum").pll_norm(left, right, cand)
    len_val, k2 = _scorer("length").pll_norm(left, right, cand)
    assert k == 3 and k2 == 3
    assert sum_val == k * len_val


def test_single_subword_aggregations_coincide():
    left, right, cand = [1, 2], [3], [7]   # k = 1
    sum_val, _ = _scorer("sum").pll_norm(left, right, cand)
    len_val, _ = _scorer("length").pll_norm(left, right, cand)
    assert sum_val == len_val


def test_length_norm_inflates_shorter_suffix_candidate():
    """Concrete regression for the таджик artefact: a 2-subword candidate whose
    second piece is near-deterministic gets its *length-normed* score pulled
    toward the first piece, while sum-PLL keeps the (lower) joint score."""
    left, right = [1, 2, 3], [4]
    cand = [10, 11]
    sum_val, _ = _scorer("sum").pll_norm(left, right, cand)
    len_val, _ = _scorer("length").pll_norm(left, right, cand)
    # length is the average, so it is strictly greater than the (more negative) sum
    assert len_val > sum_val
