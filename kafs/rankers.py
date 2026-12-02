"""Data-driven base rankers and subsampled rank tensor of KAFS (Section 2.4 of the paper).

Every ranker maps (X [n, d], y [n]) to a score [d], higher = more important; it is fitted on a random permutation of
the columns and mapped back, so learners whose result depends on column order treat the columns exchangeably.
Ranks are rank01 = 1 - pos / (d - 1) for 0-based descending rank pos (1 = best; Eq. 1); ties are broken at random.
Regression rankers: F statistic (f_regression), k-NN mutual information (k = 3), MRMD score (|Pearson| with y plus
mean Euclidean distance, each min-max normalised), LightGBM regressor total gain (300 rounds), |coef| of LassoCV,
ElasticNetCV (l1_ratio 0.2/0.5/0.8) and RidgeCV (leave-one-out) on standardised X and centred y. Classification
rankers: the same, with the F statistic of the point-biserial correlation, mutual_info_classif and an LGBM classifier.
LightGBM gives the standalone LightGBM-gain ranking; the other six (CONSENSUS) enter the Markov-chain consensus.

SLOTS preserves the seed and tie-breaking slot layout used in the paper's benchmark runs (skipping the unused slot in
SKIPPED) so the seven rankers reproduce the reported results bit for bit.
"""
import time
import warnings

import numpy as np
from threadpoolctl import threadpool_limits

R_DEFAULT, FRAC_DEFAULT = 8, 0.8                                 # subsamples per fold, fraction of rows (per class)

SLOTS = ("f_regression", "mi_knn", "mrmd_eu", "rf_mdi", "lgbm_gain", "lasso_cv", "enet_cv", "ridge_cv")
SKIPPED = ("rf_mdi",)                                               # skipped slot (kept for seed/tie-breaking layout)
RANKERS = tuple(n for n in SLOTS if n not in SKIPPED)               # the 7 base rankers fitted, in tensor order
CONSENSUS = tuple(n for n in RANKERS if n != "lgbm_gain")           # the 6 rankers entering the consensus
KEEP = [SLOTS.index(n) for n in RANKERS]                            # tensor indices in SLOTS

CV_FOLDS = 5

PATH_ALPHAS, PATH_EPS, PATH_TOL, PATH_MAX_ITER = 50, 1e-2, 1e-3, 1000

LGBM_ROUNDS = 300

ENET_L1_RATIOS = (0.2, 0.5, 0.8)

MI_NEIGHBORS = 3

DIST_CHUNK = 2048

def _seed(rng):
    return int(rng.integers(0, 2**31 - 1))

def _standardize(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0  # constant column -> all zeros
    return (X - mu) / sd

def _kfold(rng):
    from sklearn.model_selection import KFold
    return KFold(n_splits=CV_FOLDS, shuffle=True, random_state=_seed(rng))

def _f_regression(X, y, rng, n_jobs):
    from sklearn.feature_selection import f_regression
    F, _ = f_regression(X, y, force_finite=True)  # constant column -> F = 0
    return F

def _mi_knn(X, y, rng, n_jobs):
    from sklearn.feature_selection import mutual_info_regression
    return mutual_info_regression(X, y, discrete_features=False, n_neighbors=MI_NEIGHBORS,
                                  random_state=_seed(rng), n_jobs=n_jobs)

def mean_euclidean_distance(Xs, chunk=DIST_CHUNK):
    """Row-mean of the d x d matrix of Euclidean distances between the columns of Xs (self-distance 0
    included, divided by d), as MRMD.Euclidean(); computed in column chunks to bound memory."""
    d = Xs.shape[1]
    sq = np.einsum("ij,ij->j", Xs, Xs)
    out = np.empty(d)
    for a in range(0, d, chunk):
        b = min(a + chunk, d)
        d2 = sq[a:b, None] + sq[None, :] - 2.0 * (Xs[:, a:b].T @ Xs)
        np.maximum(d2, 0.0, out=d2)
        d2[np.arange(b - a), np.arange(a, b)] = 0.0  # exact zero self-distance (no cancellation residue)
        out[a:b] = np.sqrt(d2).sum(axis=1) / d
    return out

def _minmax(v):
    lo, hi = v.min(), v.max()
    return np.zeros_like(v) if hi == lo else (v - lo) / (hi - lo)

def _mrmd_eu(X, y, rng, n_jobs):
    # MRMD.run2(mode="euc"): min-max scale X; relevance |Pearson(x_j, y)|; redundancy term = mean Euclidean
    # distance of x_j to all columns (larger = less redundant); both min-max normalised and summed.
    lo, hi = X.min(axis=0), X.max(axis=0)
    rng_ = hi - lo
    rng_[rng_ == 0] = 1.0
    Xm = (X - lo) / rng_
    xc = Xm - Xm.mean(axis=0)
    yc = y - y.mean()
    num = xc.T @ yc
    den = np.sqrt((xc ** 2).sum(axis=0) * (yc ** 2).sum())
    p = np.where(den < 1e-10, 0.0, np.abs(num) / np.where(den < 1e-10, 1.0, den))
    e = mean_euclidean_distance(Xm)
    s = _minmax(p) + _minmax(e)
    return s / s.max() if s.max() > 0 else s

def _lgbm_gain(X, y, rng, n_jobs):
    from lightgbm import LGBMRegressor
    m = LGBMRegressor(n_estimators=LGBM_ROUNDS, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                      importance_type="gain", random_state=_seed(rng), n_jobs=n_jobs, deterministic=True,
                      force_row_wise=True, verbose=-1)
    return m.fit(X, y).booster_.feature_importance(importance_type="gain").astype(float)

def _fit_quiet(model, X, y):
    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X, y)
    return model

def _lasso_cv(X, y, rng, n_jobs):
    from sklearn.linear_model import LassoCV
    m = LassoCV(alphas=PATH_ALPHAS, eps=PATH_EPS, tol=PATH_TOL, max_iter=PATH_MAX_ITER, cv=_kfold(rng),
                n_jobs=n_jobs)
    return np.abs(_fit_quiet(m, _standardize(X), y - y.mean()).coef_)

def _enet_cv(X, y, rng, n_jobs):
    from sklearn.linear_model import ElasticNetCV
    m = ElasticNetCV(l1_ratio=list(ENET_L1_RATIOS), alphas=PATH_ALPHAS, eps=PATH_EPS, tol=PATH_TOL,
                     max_iter=PATH_MAX_ITER, cv=_kfold(rng), n_jobs=n_jobs)
    return np.abs(_fit_quiet(m, _standardize(X), y - y.mean()).coef_)

def _ridge_cv(X, y, rng, n_jobs):
    from sklearn.linear_model import RidgeCV
    n = X.shape[0]
    # efficient leave-one-out CV; grid scaled with n because standardized columns have squared norm n
    m = RidgeCV(alphas=n * np.logspace(-4, 3, 29)).fit(_standardize(X), y - y.mean())
    return np.abs(m.coef_)

_FUNCS = {"f_regression": _f_regression, "mi_knn": _mi_knn, "mrmd_eu": _mrmd_eu, "lgbm_gain": _lgbm_gain,
          "lasso_cv": _lasso_cv, "enet_cv": _enet_cv, "ridge_cv": _ridge_cv}

def _check_xy(X, y):
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64).ravel()
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError(f"bad shapes X {X.shape} y {y.shape}")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("X and y must be finite (impute first)")
    if X.shape[1] < 2 or X.shape[0] < 2 * CV_FOLDS:
        raise ValueError(f"need d >= 2 and n >= {2 * CV_FOLDS}, got X {X.shape}")
    return X, y

def score(name, X, y, seed, n_jobs=1):
    """Score of every column under ranker `name` (higher = more important), fit on a random column permutation.
    `seed` (int, tuple of ints or np.random.SeedSequence) fixes the permutation and the ranker's own randomness."""
    X, y = _check_xy(X, y)
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    perm = rng.permutation(d)
    with threadpool_limits(limits=n_jobs):
        s_perm = np.asarray(_FUNCS[name](X[:, perm], y, rng, n_jobs), dtype=np.float64)
    if s_perm.shape != (d,):
        raise RuntimeError(f"{name} returned shape {s_perm.shape}, expected ({d},)")
    s = np.empty(d)
    s[perm] = s_perm
    return s

def rank01(scores, rng):
    """Normalised ranks of a [..., d] score array: 1 = most important, 0 = least, i.e. 1 - pos / (d - 1)
    with pos the 0-based position in the descending order. NaN scores rank last. Ties (equal scores, and
    NaNs among themselves) are broken uniformly at random with `rng`."""
    scores = np.asarray(scores, dtype=np.float64)
    d = scores.shape[-1]
    flat = scores.reshape(-1, d)
    out = np.empty(flat.shape, dtype=np.float64)
    grid = 1.0 - np.arange(d) / max(d - 1, 1)
    for i, s in enumerate(flat):
        key = np.where(np.isnan(s), np.inf, -s)
        order = np.lexsort((rng.random(d), key))
        out[i, order] = grid
    return out.reshape(scores.shape)

assert tuple(_FUNCS) == RANKERS



def _f_two_class(X, y, rng, n_jobs):
    from sklearn.feature_selection import r_regression
    with np.errstate(invalid="ignore", divide="ignore"):
        r = r_regression(X, y, force_finite=True)              # constant column -> 0
    r = np.where(np.isfinite(r) & (np.abs(r) <= 1.0 + 1e-6), r, 0.0)   # near-constant column: r = +-inf -> 0
    r2 = np.clip(r ** 2, 0.0, 1.0)
    return r2 / np.maximum(1.0 - r2, 1e-12) * (X.shape[0] - 2)

def _mi_knn_cls(X, y, rng, n_jobs):
    from sklearn.feature_selection import mutual_info_classif
    return mutual_info_classif(X, y.astype(np.int64), discrete_features=False, n_neighbors=MI_NEIGHBORS,
                               random_state=_seed(rng), n_jobs=n_jobs)

def _lgbm_gain_cls(X, y, rng, n_jobs):
    from lightgbm import LGBMClassifier
    m = LGBMClassifier(n_estimators=LGBM_ROUNDS, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                       importance_type="gain", random_state=_seed(rng), n_jobs=n_jobs, deterministic=True,
                       force_row_wise=True, verbose=-1)
    return m.fit(X, y.astype(np.int64)).booster_.feature_importance(importance_type="gain").astype(float)

FUNCS_CLS = dict(_FUNCS, f_regression=_f_two_class, mi_knn=_mi_knn_cls, lgbm_gain=_lgbm_gain_cls)
assert tuple(FUNCS_CLS) == RANKERS

def check_binary(y):
    y = np.asarray(y, dtype=np.float64).ravel()
    if not np.array_equal(np.unique(y), [0.0, 1.0]):
        raise ValueError("y must be a 0/1 label with both classes present")
    return y

def score_cls(name, X, y, seed, n_jobs=1):
    """As score, with the binary-label functions."""
    X, y = _check_xy(X, y)
    y = check_binary(y)
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    perm = rng.permutation(d)
    with threadpool_limits(limits=n_jobs):
        s_perm = np.asarray(FUNCS_CLS[name](X[:, perm], y, rng, n_jobs), dtype=np.float64)
    if s_perm.shape != (d,):
        raise RuntimeError(f"{name} returned shape {s_perm.shape}, expected ({d},)")
    s = np.empty(d)
    s[perm] = s_perm
    return s

def subsamples_cls(y, R, frac, seed_key):
    """[R, m] sorted row indices: `frac` of the rows of each class, without replacement."""
    rng = np.random.default_rng(list(seed_key) + [101])
    groups = [np.flatnonzero(y == c) for c in (0.0, 1.0)]
    out = []
    for _ in range(R):
        rows = np.concatenate([rng.choice(g, int(round(frac * len(g))), replace=False) for g in groups])
        out.append(np.sort(rows))
    return np.stack(out)

def _build(fn, X, y, seed_key, sub):
    """Run the 7 base rankers on subsamples `sub` [R, m] with score function `fn` (score or score_cls).

    Each ranker uses the seed of its slot in SLOTS, seed_key + (202, r, 1000 + slot); ranks are computed over the
    SLOTS layout and sliced to KEEP so tie-breaking draws match the paper's benchmark runs.
    Returns (rank01 [R, 7, d] float64, score [R, 7, d], seconds per ranker).
    """
    R = sub.shape[0]
    sc = np.zeros((R, len(SLOTS), X.shape[1]))
    secs = dict.fromkeys(RANKERS, 0.0)
    for r in range(R):
        Xr, yr = X[sub[r]], y[sub[r]]
        for m, name in enumerate(SLOTS):
            if name in SKIPPED:
                continue
            t0 = time.time()
            sc[r, m] = fn(name, Xr, yr, seed_key + (202, r, 1000 + m))
            secs[name] += time.time() - t0
    rank = rank01(sc, np.random.default_rng(list(seed_key) + [303]))
    return np.ascontiguousarray(rank[:, KEEP, :]), np.ascontiguousarray(sc[:, KEEP, :]), secs


def build_cls(X, y, seed_key, R=R_DEFAULT, frac=FRAC_DEFAULT, n_jobs=1):
    """(rank01 [R, 7, d] float64, score [R, 7, d], sub_rows [R, m], seconds per ranker)."""
    y = check_binary(y)
    seed_key = tuple(int(s) for s in seed_key)
    sub = subsamples_cls(y, R, frac, seed_key)
    rank, sc, secs = _build(lambda name, Xr, yr, seed: score_cls(name, Xr, yr, seed, n_jobs), X, y, seed_key, sub)
    return rank, sc, sub, secs


def subsamples_reg(n, R, frac, seed_key):
    """[R, m] sorted row indices: a fraction `frac` of all rows, without replacement (no classes)."""
    rng = np.random.default_rng(list(seed_key) + [101])
    m_rows = int(round(frac * n))
    return np.stack([np.sort(rng.choice(n, m_rows, replace=False)) for _ in range(R)])


def build_reg(X, y, seed_key, R=R_DEFAULT, frac=FRAC_DEFAULT, n_jobs=1):
    """(rank01 [R, 7, d] float64, score [R, 7, d], sub_rows [R, m], seconds per ranker): build_cls with the
    regression rankers and subsamples of all rows; seeds as build_cls."""
    seed_key = tuple(int(s) for s in seed_key)
    sub = subsamples_reg(len(y), R, frac, seed_key)
    rank, sc, secs = _build(lambda name, Xr, yr, seed: score(name, Xr, yr, seed, n_jobs), X, y, seed_key, sub)
    return rank, sc, sub, secs


def build(X, y, seed_key, task, R=R_DEFAULT, frac=FRAC_DEFAULT, n_jobs=1):
    """Stage A of KAFS: 7 base rankers x R subsamples of the training rows -> (rank01 [R, 7, d], score, rows, secs).
    task "classification" (0/1 label, stratified subsamples, binary-label rankers) or "regression"."""
    if task == "classification":
        return build_cls(X, y, seed_key, R, frac, n_jobs)
    if task == "regression":
        return build_reg(X, y, seed_key, R, frac, n_jobs)
    raise ValueError(f"unknown task {task!r}")
