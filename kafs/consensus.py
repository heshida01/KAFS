"""Consensus ranking of KAFS: damped MC2 Markov-chain rank aggregation (Eqs. 2-3 of the paper).

From feature j', the walk picks one of the R x M lists uniformly and moves uniformly to a feature ranked at or above
j' in that list (including j' itself); damping PR_DAMP with uniform teleportation; the stationary distribution found
by power iteration is the consensus score.
"""
import numpy as np


def _position(rank01):
    """Rank position 1 (best) .. d (worst) from rank01 = (d - position) / (d - 1)."""
    d = rank01.shape[-1]
    return np.rint((1.0 - rank01.astype(np.float64)) * (d - 1)) + 1.0


PR_DAMP = 0.85

PR_TOL = 1e-12

PR_ITERS = 1000


def pagerank_consensus(r01):
    """[d] score (larger = better) from the rank01 tensor [R, M, d] (1 = best, each list a permutation).

    Computes the stationary distribution of the damped MC2 chain of Dwork et al. (2001) (Eqs. 2-3 of the paper) without
    materialising the d x d transition matrix: sorting each list by position, the inflow to position i is
    sum_{p >= i} r_p / p, averaged over lists and combined with uniform teleportation (1 - PR_DAMP) / d.
    """
    Rn, Mn, d = r01.shape
    pos = _position(r01).reshape(Rn * Mn, d)
    grid = np.arange(1, d + 1, dtype=np.float64)
    order = np.argsort(pos, axis=1, kind="stable")              # order[l, i] = the feature at position i + 1
    if not np.array_equal(np.take_along_axis(pos, order, axis=1), np.broadcast_to(grid, pos.shape)):
        raise ValueError("pagerank_consensus: a list is not a permutation of the positions 1..d")
    flat, n_lists = order.ravel(), order.shape[0]
    q = 1.0 / n_lists
    r = np.full(d, 1.0 / d)
    for _ in range(PR_ITERS):
        xs = r[order] / grid                                    # [lists, d] in position order
        incl = np.cumsum(xs[:, ::-1], axis=1)[:, ::-1]          # sum over positions >= i (self included)
        new = PR_DAMP * np.bincount(flat, weights=(incl * q).ravel(), minlength=d) + (1.0 - PR_DAMP) / d
        delta = float(np.abs(new - r).sum())
        r = new
        if delta < PR_TOL:
            break
    else:
        raise ValueError("pagerank_consensus: no convergence")
    if not np.isfinite(r).all() or abs(float(r.sum()) - 1.0) > 1e-6:
        raise ValueError("pagerank_consensus: the scores are not a distribution")
    return r
