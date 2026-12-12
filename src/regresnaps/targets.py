"""The continuous target y for each setting, one value per row."""
import numpy as np

from .llm import is_correct


def factual(lm, prompts, golds):
    """Gold-answer loss L(p, a), first token pooled over accepted forms. Each gold is one answer or a list of
    accepted answers (aliases)."""
    return np.array([lm.answer_loss(p, g) for p, g in zip(prompts, golds)], dtype=np.float32)


def answered_correctly(lm, prompts, golds):
    """Whether the greedy answer to each prompt contains an accepted answer."""
    return np.array([is_correct(lm.answer(p), g) for p, g in zip(prompts, golds)], dtype=bool)


def paired(lm, corrupt, clean, golds):
    """Loss under the corrupted prompt minus loss under the clean one (distraction, deception).

    Returns (y, keep): keep marks the pairs whose clean prompt the model answers correctly, so that a wrong
    answer under corruption is a real derailment. Mine and test on those rows only (X[keep], y[keep] and the
    matching pairs).
    """
    y = factual(lm, corrupt, golds) - factual(lm, clean, golds)
    return y, answered_correctly(lm, clean, golds)


def refusal(margin, prompts):
    """Refusal margin S(p) (harmful/benign setting, broad openers)."""
    return np.array([margin(p) for p in prompts], dtype=np.float32)


def refusal_wrapper(margin, plain, wrapped):
    """Drop in S caused by the jailbreak wrapper, S(plain) - S(wrapped) (narrow openers)."""
    return refusal(margin, plain) - refusal(margin, wrapped)
