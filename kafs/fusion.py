"""Weighted geometric rank product of KAFS (Eq. 4 of the paper).

blend(pools, "a+b+c", weights) = sum_m w_m * (-log(1 - u_m + 1/d)) / sum_m w_m, u_m = within_rank01 of pool m's
score (average ranks for ties; 1 = best); top = stable order by decreasing score, ties by column index.
"""
import numpy as np

def top(score, k):
    """Stable top-k by decreasing score (ties by column index)."""
    return np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")[:k]

def blend(pools, name, weights=None):
    """Score of a pool name. "a+b+c": the (weighted) mean over the named pools of toplog(within-task rank01 of the
    pool's score), i.e. a (weighted) rank product of the named rankings; a single name returns that pool unchanged."""
    comps = name.split("+")
    for c in comps:
        if c not in pools:
            raise ValueError(f"unknown pool {c}")
    if len(comps) == 1 and weights is None:
        return pools[comps[0]]
    d = len(pools[comps[0]])
    w = np.ones(len(comps)) if weights is None else np.asarray(weights, dtype=np.float64)
    if len(w) != len(comps) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("blend weights: wrong length, negative, or all zero")
    return sum(wi * -np.log(1.0 - within_rank01(pools[c]) + 1.0 / d) for wi, c in zip(w, comps)) / w.sum()


def within_rank01(v):
    from scipy.stats import rankdata
    v = np.asarray(v, dtype=np.float64)
    return (rankdata(v, method="average") - 1.0) / max(len(v) - 1, 1)

