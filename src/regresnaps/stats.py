"""Support, effect sizes, permutation test, specificity and calibration."""
import numpy as np


def fires(X, pattern):
    """Rows on which every feature of the pattern is active."""
    return np.all(X[:, list(pattern)] > 0, axis=1)


def min_support(n_rows):
    return max(5, min(15, int(0.001 * n_rows)))


def gap(y, fire):
    return float(y[fire].mean() - y[~fire].mean())


def median_gap(y, fire):
    return float(np.median(y[fire]) - np.median(y[~fire]))


def t_stat(y, fire):
    n, k = len(y), int(fire.sum())
    se = y.std() * np.sqrt(1 / k + 1 / (n - k))
    return gap(y, fire) / se if se > 0 else 0.0


def permutation_pvalue(y, fire, rng, n_perm=150):
    """Two-sided test of the firing-vs-non-firing gap against shuffled targets."""
    observed = abs(gap(y, fire))
    hits = sum(abs(gap(rng.permutation(y), fire)) >= observed for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def is_significant(X, y, pattern, rng, alpha=0.05, n_perm=150):
    fire = fires(X, pattern)
    k, n = int(fire.sum()), len(y)
    ms = min_support(n)
    if k < ms or k > n - ms:
        return False
    return permutation_pvalue(y, fire, rng, n_perm) < alpha


def specificity(X, y, pattern, pool, rng, n_controls=10, max_tries=2500):
    """Percent of size- and support-matched random feature sets whose median target is below the pattern's."""
    fire = fires(X, pattern)
    k, target = int(fire.sum()), np.median(y[fire])
    pool = np.array([f for f in pool if f not in set(pattern)])
    ms = min_support(len(y))
    medians, tries = [], 0
    while len(medians) < n_controls and tries < max_tries:
        tries += 1
        ctrl = rng.choice(pool, len(pattern), replace=False)
        cf = fires(X, ctrl)
        kc = int(cf.sum())
        if abs(kc - k) > max(5, 0.5 * k):
            continue
        if kc >= ms:
            medians.append(np.median(y[cf]))
    return 100 * np.mean(np.array(medians) < target) if medians else None


def calibrate(X, y, patterns, ridge_alpha=10.0, log_var_floor=-2.0):
    """Joint OLS effect of each pattern on y, and a ridge fit of its log-variance shift.

    Returns (mean_effect, log_var_effect), one value per pattern. Patterns that never fire get no effect.
    """
    y = np.asarray(y, dtype=np.float64)
    Z = np.column_stack([fires(X, p) for p in patterns]).astype(np.float64) if patterns else np.zeros((len(y), 0))
    A = np.column_stack([np.ones(len(y)), Z])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    target = np.clip(np.log(resid ** 2 + 1e-8), log_var_floor, None)
    reg = ridge_alpha * np.eye(A.shape[1])
    reg[0, 0] = 0.0
    beta_var = np.linalg.solve(A.T @ A + reg, A.T @ target)
    return beta[1:], beta_var[1:]


def dedup(patterns, jaccard=0.5):
    """Keep patterns in the given order (strongest first), dropping any that overlaps a kept one by >= jaccard."""
    kept = []
    for p in patterns:
        s = set(p)
        if all(len(s & k) / len(s | k) < jaccard for k in kept):
            kept.append(s)
    return [sorted(k) for k in kept]
