"""Hyperparameter search with five objectives, run on the mining rows only."""
import numpy as np
import optuna

from . import stats
from .extract import extract
from .split import mining_rows
from .train import TrainConfig, fit

OBJECTIVES = ("form", "gap", "medgap", "tstat", "diverse")
SPEC_MIN = 75.0
SPEC_CAP = 60
SPEC_POOL_DENSITY = 0.005
TOP_K = 3
TRIAL_SEEDS = (0, 1)


def search_space(trial):
    return dict(
        density_floor=trial.suggest_float("density_floor", 0.00035, 0.02, log=True),
        hidden_dim=trial.suggest_int("hidden_dim", 715, 4000, step=85),
        n_components=trial.suggest_categorical("num_heads", [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
        z_threshold=trial.suggest_float("z_threshold", 0.3, 2.5, step=0.1),
        t_enc=trial.suggest_float("t_enc", 0.02, 0.5, step=0.02),
        lambda_c=trial.suggest_float("lambda_c", 10.0, 200.0, step=5.0),
        epochs=trial.suggest_int("epochs", 30, 90, step=5),
        warmup_epochs=trial.suggest_int("warmup_epochs", 8, 20),
        weight_decay=trial.suggest_float("weight_decay", 0.5, 1.8, step=0.1),
    )


def train_config(p, seed):
    return TrainConfig(hidden_dim=p["hidden_dim"], n_components=p["n_components"], epochs=p["epochs"],
                       warmup_epochs=p["warmup_epochs"], lambda_c=p["lambda_c"], weight_decay=p["weight_decay"],
                       seed=seed)


def candidates(X, y, p, seed, device=None):
    """Patterns (global feature ids) of one trained model at the trial's thresholds."""
    idx = np.where(X.mean(0) >= p["density_floor"])[0]
    if len(idx) < 5:
        return []
    model = fit(X[:, idx], y, train_config(p, seed), device)
    return [[int(idx[f]) for f in pat] for pat in extract(model, p["t_enc"], p["z_threshold"])]


def _effect(name, y, fire):
    if name == "gap":
        return abs(stats.gap(y, fire))
    if name == "medgap":
        return abs(stats.median_gap(y, fire))
    return abs(stats.t_stat(y, fire))


def score(name, X, y, patterns, perm_rng, spec_rng):
    """Value of one objective for one trained model's patterns."""
    n, ms = len(y), stats.min_support(len(y))
    survivors = []
    for pat in {tuple(sorted(p)) for p in patterns}:
        fire = stats.fires(X, pat)
        k = int(fire.sum())
        if k < max(5, ms) or k > n - max(5, ms):
            continue
        if not stats.is_significant(X, y, pat, perm_rng):
            continue
        value = abs(stats.gap(y, fire)) if name in ("form", "diverse") else _effect(name, y, fire)
        survivors.append((value, pat))
    survivors.sort(key=lambda t: -t[0])

    pool = np.where(X.mean(0) >= SPEC_POOL_DENSITY)[0]
    specific = [(v, pat) for v, pat in survivors[:SPEC_CAP]
                if (stats.specificity(X, y, pat, pool, spec_rng) or 0) >= SPEC_MIN]
    if name == "form":
        return float(len(specific))
    if name == "diverse":
        return float(len(stats.dedup([pat for _, pat in specific])))
    return float(np.mean(sorted((v for v, _ in specific), reverse=True)[:TOP_K])) if specific else 0.0


def tune(X, y, objective, n_trials=55, device=None, storage=None, study_name=None):
    """Tune one objective on the mining rows. Returns the best parameters."""
    rows = mining_rows(len(y))
    Xm = (np.asarray(X)[rows] > 0).astype(np.float32)
    ym = np.asarray(y, dtype=np.float64)[rows]
    perm_rng, spec_rng = np.random.default_rng(123), np.random.default_rng(0)

    def run(trial):
        p = search_space(trial)
        values = [score(objective, Xm, ym, candidates(Xm, ym, p, s, device), perm_rng, spec_rng)
                  for s in TRIAL_SEEDS]
        return float(np.mean(values))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0),
                                storage=storage, study_name=study_name, load_if_exists=storage is not None)
    study.optimize(run, n_trials=n_trials)
    p = study.best_params
    return dict(density_floor=p["density_floor"], hidden_dim=p["hidden_dim"], n_components=p["num_heads"],
                z_threshold=p["z_threshold"], t_enc=p["t_enc"], lambda_c=p["lambda_c"], epochs=p["epochs"],
                warmup_epochs=p["warmup_epochs"], weight_decay=p["weight_decay"])
