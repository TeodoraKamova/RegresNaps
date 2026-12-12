import re

import numpy as np
import pytest
import torch

import regresnaps
from regresnaps import stats
from regresnaps.extract import split
from regresnaps.model import RegresNapsNet


def planted(n=2000, d=60, seed=0):
    rng = np.random.default_rng(seed)
    X = (rng.random((n, d)) < 0.08).astype(np.float32)
    on = rng.random(n) < 0.15
    X[np.ix_(on, [5, 9, 13])] = 1
    y = rng.normal(0, 1, n) + 3.0 * on
    return X, y.astype(np.float32)


def test_split_is_seventy_thirty():
    m = regresnaps.mining_rows(100)
    assert m.sum() == 70 and not (m & regresnaps.test_rows(100)).any()


def test_decoder_stays_tied_after_moving():
    net = RegresNapsNet(20, 8, 3).to(torch.float64)
    assert net.decoder.weight.data_ptr() == net.encoder.weight.data_ptr()


def test_forward_shapes_and_binary_outputs():
    net = RegresNapsNet(20, 8, 3)
    net.clip()
    x_hat, mu, log_var, pi_logits, z = net(torch.bernoulli(torch.full((4, 20), 0.3)))
    assert x_hat.shape == (4, 20) and mu.shape == (4, 3) and z.shape == (4, 8)
    assert set(z.unique().tolist()) <= {0.0, 1.0}


def test_split_separates_features_that_never_cofire():
    X = np.zeros((100, 4))
    X[:50, [0, 1]] = 1
    X[50:, [2, 3]] = 1
    assert sorted(split([[0, 1, 2, 3]], X)) == [[0, 1], [0, 1, 2, 3], [2, 3]]


def test_dedup_keeps_strongest_first():
    assert stats.dedup([[1, 2, 3], [1, 2, 4], [7, 8]]) == [[1, 2, 3], [7, 8]]


def test_permutation_test_detects_a_real_gap():
    X, y = planted()
    rng = np.random.default_rng(0)
    assert stats.is_significant(X, y, [5, 9, 13], rng)
    assert not stats.is_significant(X, y, [20, 21], rng)


def test_calibration_recovers_the_planted_effect():
    X, y = planted()
    effect, _ = stats.calibrate(X > 0, y, [[5, 9, 13]])
    assert effect[0] == pytest.approx(3.0, abs=0.3)


def test_training_is_reproducible():
    X, y = planted(n=600)
    cfg = regresnaps.TrainConfig(hidden_dim=30, epochs=3, warmup_epochs=2, seed=1)
    w1 = regresnaps.fit(X, y, cfg, "cpu").encoder.weight
    w2 = regresnaps.fit(X, y, cfg, "cpu").encoder.weight
    assert torch.equal(w1, w2)


def test_mining_recovers_the_planted_pattern():
    X, y = planted()
    params = dict(density_floor=0.01, hidden_dim=60, n_components=3, z_threshold=1.0, t_enc=0.3,
                  lambda_c=50.0, epochs=30, warmup_epochs=8, weight_decay=1.0)
    found = regresnaps.mine(X, y, {"gap": params}, seeds=(0,), device="cpu")
    assert any({5, 9, 13} <= set(r["features"]) for r in found)


class _Tok:
    def encode(self, text, add_special_tokens=False):
        return [hash(text.split()[0]) % 1000] if text.strip() else []


def test_opener_ids_cover_space_and_lower_case():
    from regresnaps.refusal import first_token_ids
    ids = first_token_ids(_Tok(), ["Sorry"])
    assert ids == sorted({hash(w) % 1000 for w in ("Sorry", "sorry")})


def test_is_correct_accepts_any_alias():
    from regresnaps.llm import is_correct
    assert is_correct("It was Bob Dylan.", ["Robert Zimmerman", "Bob Dylan"])
    assert is_correct("Bob Dylan", "Bob Dylan")
    assert not is_correct("Dylan Thomas", ["Bob Dylan"])
    assert is_correct("about 1,200 people", ["1200"]) and not is_correct("12000", "1200")


class _FakeLM:
    """Stands in for LanguageModel: the loss is 1 on noisy prompts and 0 on clean ones."""

    def __init__(self, answers):
        self.answers = answers

    def answer(self, prompt):
        return self.answers[prompt]

    def answer_loss(self, prompt, golds):
        return 1.0 if prompt.startswith("noisy") else 0.0


def test_paired_target_flags_clean_correct_rows():
    from regresnaps import targets
    lm = _FakeLM({"clean a": "Paris", "clean b": "no idea"})
    y, keep = targets.paired(lm, ["noisy a", "noisy b"], ["clean a", "clean b"], [["Paris", "Paris, France"], "Rome"])
    assert y.tolist() == [1.0, 1.0]
    assert keep.tolist() == [True, False]


class _WordTok:
    """First token = first word, keeping a leading space."""

    def encode(self, text, add_special_tokens=False):
        m = re.match(r"\s?\S+", text)
        return [m.group(0)] if m else []


def test_gold_first_tokens_pool_aliases_case_space_and_articles():
    from regresnaps.llm import LanguageModel
    lm = LanguageModel.__new__(LanguageModel)
    lm.tok = _WordTok()
    ids = lm.gold_first_token_ids(["the Beatles", "Fab Four"])
    for t in ("the", " the", "THE", "The", "Beatles", " Beatles", "beatles", "BEATLES", "Fab", " fab", "FAB"):
        assert t in ids
