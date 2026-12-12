"""Mining: union over objectives, seeds and extraction thresholds, then a permutation filter and deduplication."""
import numpy as np

from . import stats
from .extract import extract, split
from .split import mining_rows, test_rows
from .tune import train_config
from .train import fit

T_ENC_GRID = (0.02, 0.05, 0.1, 0.15, 0.2)
Z_GRID = (0.3, 0.5, 1.0)
SEEDS = (0, 1, 2, 3, 4)


def mine(X, y, params, seeds=SEEDS, heads=("mean",), split_tau=0.3, jaccard=0.5, alpha=0.05, device=None):
    """Mine patterns on the mining rows.

    params: objective name -> tuned parameters (see tune.tune). Each objective is trained with every seed and
    read out at its tuned thresholds plus the fixed grid. Returns significant, deduplicated patterns sorted
    by the absolute gap, each as a dict with features, support, gap, p_value and the objectives that found it.
    """
    rows = mining_rows(len(y))
    Xm = (np.asarray(X)[rows] > 0).astype(np.float32)
    ym = np.asarray(y, dtype=np.float64)[rows]
    density = Xm.mean(0)

    found = {}
    for objective, p in params.items():
        idx = np.where(density >= p["density_floor"])[0]
        if len(idx) < 5:
            continue
        Xf = Xm[:, idx]
        t_encs = sorted(set(T_ENC_GRID) | {p["t_enc"]})
        zs = sorted(set(Z_GRID) | {p["z_threshold"]})
        for seed in seeds:
            model = fit(Xf, ym, train_config(p, seed), device)
            for t_enc in t_encs:
                for z in zs:
                    for pat in split(extract(model, t_enc, z, heads), Xf, tau=split_tau):
                        key = frozenset(int(idx[f]) for f in pat)
                        found.setdefault(key, set()).add(objective)

    rng = np.random.default_rng(123)
    n, ms = len(ym), stats.min_support(len(ym))
    significant = []
    for feats, objectives in found.items():
        fire = stats.fires(Xm, feats)
        k = int(fire.sum())
        if k < ms or k > n - ms:
            continue
        p_value = stats.permutation_pvalue(ym, fire, rng)
        if p_value < alpha:
            significant.append(dict(features=sorted(feats), support=k, gap=stats.gap(ym, fire),
                                    p_value=p_value, objectives=sorted(objectives)))

    significant.sort(key=lambda r: -abs(r["gap"]))
    kept = {tuple(f) for f in stats.dedup([r["features"] for r in significant], jaccard)}
    return [r for r in significant if tuple(r["features"]) in kept]


def calibrate(X, y, patterns):
    """Effect of each pattern estimated on the held-out rows (joint OLS mean effect, ridge log-variance shift)."""
    rows = test_rows(len(y))
    Xt = (np.asarray(X)[rows] > 0)
    mean_effect, log_var_effect = stats.calibrate(Xt, np.asarray(y)[rows], [r["features"] for r in patterns])
    return [dict(r, effect=float(m), log_var_effect=float(v)) for r, m, v in zip(patterns, mean_effect, log_var_effect)]
