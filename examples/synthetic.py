"""Plant three feature conjunctions that shift a continuous target, then recover them with RegresNaps (CPU)."""
import numpy as np

import regresnaps


def make_data(n=4000, d=150, density=0.08, seed=0):
    rng = np.random.default_rng(seed)
    X = (rng.random((n, d)) < density).astype(np.float32)
    planted = {(3, 17, 42): 3.0, (60, 61, 88): -2.5, (100, 120, 140): 2.0}
    y = rng.normal(0.0, 1.0, n)
    which = rng.integers(0, 10, n)
    for k, (feats, effect) in enumerate(planted.items()):
        on = which == k
        X[np.ix_(on, list(feats))] = 1
        y[on] += effect
    return X, y.astype(np.float32), planted


def main():
    X, y, planted = make_data()
    params = dict(density_floor=0.01, hidden_dim=300, n_components=3, z_threshold=1.0, t_enc=0.3,
                  lambda_c=50.0, epochs=40, warmup_epochs=10, weight_decay=1.0)
    patterns = regresnaps.mine(X, y, {"gap": params}, seeds=(0, 1), device="cpu")
    patterns = regresnaps.calibrate(X, y, patterns)

    print(f"{len(patterns)} patterns mined on the mining rows, effects estimated on the held-out rows")
    for r in patterns[:10]:
        print(f"  {r['features']}  support {r['support']:4d}  gap {r['gap']:+.2f}  held-out effect {r['effect']:+.2f}")
    print("planted:", {k: v for k, v in planted.items()})


if __name__ == "__main__":
    main()
