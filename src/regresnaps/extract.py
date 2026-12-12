"""Reading patterns out of a trained model."""
import numpy as np
import torch


def _zscore(s):
    return (s - s.mean()) / (s.std() + 1e-8)


def unit_scores(model, head="mean"):
    """Score per unit: the larger |z| of its mixture-weighted shift sum_k pi_k W[k, j] and its peak |W[k, j]|."""
    W = (model.head.mu if head == "mean" else model.head.log_var).weight.detach().cpu()
    pi = model.head.pi().detach().cpu()
    weighted = pi @ W
    peak = W.abs().max(0).values
    return torch.maximum(_zscore(weighted).abs(), _zscore(peak).abs())


def extract(model, t_enc, z_threshold, heads=("mean",)):
    """Feature sets of units whose score passes z_threshold on any of heads (mean or variance).
    A unit's features are the encoder weights above t_enc, units with fewer than two features are skipped.
    """
    members = (model.encoder.weight.detach().cpu() > t_enc)
    keep = torch.zeros(members.shape[0], dtype=torch.bool)
    for head in heads:
        keep |= unit_scores(model, head) > z_threshold
    patterns, seen = [], set()
    for u in torch.where(keep)[0].tolist():
        feats = tuple(torch.where(members[u])[0].tolist())
        if len(feats) >= 2 and feats not in seen:
            seen.add(feats)
            patterns.append(list(feats))
    return patterns


def split(patterns, X, tau=0.3, min_support=0.02):
    """Split each pattern into the connected components of its co-firing graph.
    Two features are linked when the Jaccard similarity of their firing sets is at least tau. Components
    firing on at least `min_support` of the rows are kept, if a pattern splits, the whole pattern is kept too.
    """
    out, seen = [], set()

    def emit(p):
        p = tuple(sorted(p))
        if p not in seen:
            seen.add(p)
            out.append(list(p))

    for p in patterns:
        p = sorted(p)
        Xp = np.asarray(X[:, p], dtype=np.float64)
        co = Xp.T @ Xp / len(X)
        supp = np.diag(co)
        union = supp[:, None] + supp[None, :] - co
        with np.errstate(divide="ignore", invalid="ignore"):
            jac = np.where(union > 0, co / union, 0.0)
        parent = list(range(len(p)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for a in range(len(p)):
            for b in range(a + 1, len(p)):
                if jac[a, b] >= tau:
                    parent[find(a)] = find(b)
        groups = {}
        for a in range(len(p)):
            groups.setdefault(find(a), []).append(p[a])
        comps = [sorted(g) for g in groups.values() if np.all(X[:, sorted(g)] == 1, axis=1).mean() >= min_support]
        comps = comps or [p]
        if len(comps) > 1:
            emit(p)
        for c in comps:
            emit(c)
    return out
