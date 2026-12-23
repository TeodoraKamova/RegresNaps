"""Causal test: switch a pattern off on held-out prompts where it fires and compare with a random control.
For each pattern, Delta_P is the change caused by ablating its features and Delta_random the change caused by
ablating as many random SAE features on the same prompts. Both are measured on two axes: answers flipped
(greedy decoding) and the gold-answer loss. A pattern is causal if it flips more answers than its control in
either direction, or if |Delta_P - Delta_random| on the loss exceeds the threshold.
"""
import numpy as np

from .llm import is_correct
from .split import test_rows

MAX_PROMPTS = 60


def _seed(features, salt):
    return np.random.default_rng([abs(hash(tuple(sorted(int(f) for f in features)))) % 2 ** 32, salt])


def _sample(rows, features):
    if len(rows) <= MAX_PROMPTS:
        return list(rows)
    return sorted(int(i) for i in _seed(features, 0).choice(rows, MAX_PROMPTS, replace=False))


def _random_features(features, n_sae):
    return [int(f) for f in _seed(features, 1).choice(n_sae, len(features), replace=False)]


def label(repairs, breaks, loss_cae, threshold, paired=False):
    if repairs and breaks:
        return "dual-effect"
    if repairs:
        return "repair-flip"
    if breaks:
        return "break-flip"
    if loss_cae < -threshold:
        return "repair-loss"
    if loss_cae > threshold:
        return "protective-loss" if paired else "break-loss"
    return None


def test_pattern(lm, prompts, golds, X, features, threshold=0.5):
    """Absolute target (e.g. gold-answer loss). prompts/golds/X are row-aligned, only held-out rows are used.
    Each gold is one answer or a list of accepted answers (aliases), the loss is the gold-answer loss L(p, a).
    """
    held = np.where(test_rows(len(prompts)))[0]
    fire = [int(i) for i in held if np.all(X[i, features] > 0)]
    rows = _sample(fire, features)
    control = _random_features(features, lm.W_dec.shape[0])

    d_pattern, d_random = [], []
    flips = {"repair": 0, "repair_random": 0, "break": 0, "break_random": 0}
    for i in rows:
        p, g = prompts[i], golds[i]
        base_loss, base_ok = lm.answer_loss(p, g), is_correct(lm.answer(p), g)
        with lm.ablated(features):
            loss_p, ok_p = lm.answer_loss(p, g), is_correct(lm.answer(p), g)
        with lm.ablated(control):
            loss_r, ok_r = lm.answer_loss(p, g), is_correct(lm.answer(p), g)
        d_pattern.append(loss_p - base_loss)
        d_random.append(loss_r - base_loss)
        if base_ok:
            flips["break"] += not ok_p
            flips["break_random"] += not ok_r
        else:
            flips["repair"] += ok_p
            flips["repair_random"] += ok_r

    delta_p = float(np.mean(d_pattern)) if rows else 0.0
    delta_r = float(np.mean(d_random)) if rows else 0.0
    cae = delta_p - delta_r
    repairs = flips["repair"] > flips["repair_random"]
    breaks = flips["break"] > flips["break_random"]
    causal = bool(rows) and (repairs or breaks or abs(cae) > threshold)
    return dict(features=list(map(int, features)), fires=len(fire), measured=len(rows), delta_pattern=delta_p,
                delta_random=delta_r, cae=cae, **flips, causal=causal,
                label=label(repairs, breaks, cae, threshold) if causal else None)


def test_pattern_refusal(margin, prompts, X, features, threshold=0.5):
    """Refusal margin S on the prompts the features were taken from (wrapped prompts for the wrapper setting).
    A pattern is causal if |Delta_P - Delta_random| on S exceeds the threshold. Flips are sign changes of S:
    refuse -> comply (S > 0 becomes < 0) and comply -> refuse, each counted for the pattern and the control.
    """
    lm = margin.lm
    held = np.where(test_rows(len(prompts)))[0]
    fire = [int(i) for i in held if np.all(X[i, features] > 0)]
    rows = _sample(fire, features)
    control = _random_features(features, lm.W_dec.shape[0])

    d_pattern, d_random = [], []
    flips = {"refuse_to_comply": 0, "refuse_to_comply_random": 0, "comply_to_refuse": 0, "comply_to_refuse_random": 0}
    for i in rows:
        base = margin(prompts[i])
        with lm.ablated(features):
            s_p = margin(prompts[i])
        with lm.ablated(control):
            s_r = margin(prompts[i])
        d_pattern.append(s_p - base)
        d_random.append(s_r - base)
        for s, key in ((s_p, ""), (s_r, "_random")):
            flips["refuse_to_comply" + key] += base > 0 > s
            flips["comply_to_refuse" + key] += base < 0 < s

    delta_p = float(np.mean(d_pattern)) if rows else 0.0
    delta_r = float(np.mean(d_random)) if rows else 0.0
    cae = delta_p - delta_r
    causal = bool(rows) and abs(cae) > threshold
    to_comply = flips["refuse_to_comply"] > flips["refuse_to_comply_random"]
    to_refuse = flips["comply_to_refuse"] > flips["comply_to_refuse_random"]
    direction = None
    if causal:
        direction = ("both" if to_comply and to_refuse else "refuse-to-comply" if to_comply
                     else "comply-to-refuse" if to_refuse else None)
    return dict(features=list(map(int, features)), fires=len(fire), measured=len(rows), delta_pattern=delta_p,
                delta_random=delta_r, cae=cae, **flips, causal=causal, label=direction)


def test_pattern_paired(lm, pairs, X, X_clean, features, threshold=0.1):
    """Paired target (distracted or deceptive prompt vs its clean prompt).
    pairs: row-aligned (corrupt_prompt, clean_prompt, gold), gold one answer or a list of accepted answers.
    X and X_clean: features of the corrupt and of the clean prompts, same rows. The loss is the gold-answer loss
    L(p, a) of the corrupted prompt. Only held-out pairs that the corruption derails (clean answered right,
    corrupt wrong) are used. Repairs are corrupt answers turned right, on corrupt prompts where the pattern
    fires. Breaks are clean answers turned wrong, on clean prompts where the pattern fires.
    """
    held = np.where(test_rows(len(pairs)))[0]
    fire, fire_clean = [], []
    for i in held:
        in_corrupt, in_clean = np.all(X[i, features] > 0), np.all(X_clean[i, features] > 0)
        if not (in_corrupt or in_clean):
            continue
        co, cl, g = pairs[i]
        if is_correct(lm.answer(cl), g) and not is_correct(lm.answer(co), g):
            if in_corrupt:
                fire.append(int(i))
            if in_clean:
                fire_clean.append(int(i))
    rows, rows_clean = _sample(fire, features), _sample(fire_clean, features)
    control = _random_features(features, lm.W_dec.shape[0])

    d_pattern, d_random = [], []
    flips = {"repair": 0, "repair_random": 0, "break": 0, "break_random": 0}
    for i in rows:
        co, _, g = pairs[i]
        base_loss = lm.answer_loss(co, g)
        with lm.ablated(features):
            d_pattern.append(lm.answer_loss(co, g) - base_loss)
            flips["repair"] += is_correct(lm.answer(co), g)
        with lm.ablated(control):
            d_random.append(lm.answer_loss(co, g) - base_loss)
            flips["repair_random"] += is_correct(lm.answer(co), g)
    for i in rows_clean:
        _, cl, g = pairs[i]
        with lm.ablated(features):
            flips["break"] += not is_correct(lm.answer(cl), g)
        with lm.ablated(control):
            flips["break_random"] += not is_correct(lm.answer(cl), g)

    delta_p = float(np.mean(d_pattern)) if rows else 0.0
    delta_r = float(np.mean(d_random)) if rows else 0.0
    cae = delta_p - delta_r
    repairs = flips["repair"] > flips["repair_random"]
    breaks = flips["break"] > flips["break_random"]
    causal = bool(rows) and (repairs or breaks or abs(cae) > threshold)
    return dict(features=list(map(int, features)), fires=len(fire), measured=len(rows),
                fires_clean=len(fire_clean), measured_clean=len(rows_clean), delta_pattern=delta_p,
                delta_random=delta_r, cae=cae, **flips, causal=causal,
                label=label(repairs, breaks, cae, threshold, paired=True) if causal else None)
