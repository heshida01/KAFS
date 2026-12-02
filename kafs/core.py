"""KAFS: rank and select features of a tabular data set, combining data-driven rankings with an LLM prior.

Pipeline (training rows only; see Section 2 of the paper):
  1. base rankers  7 base rankers x 8 subsamples (80% of the rows, per class for a 0/1 label) -> rank tensor [8, 7, d]
  2. data pools    LightGBM gain = mean of its 8 rankings; consensus = damped MC2 Markov-chain aggregation of the
                   48 lists of the six other rankers (F statistic, mutual information, MRMD, LASSO, elastic net, ridge)
  3. fusion        weighted geometric rank product of (LightGBM gain, consensus, LLM prior) with weights (1, 1, 8);
                   the top `pool_size` (30) features form the candidate pool
  4. selection     anchored forward selection of `kmax` (20) features: take the next pool feature unless the best
                   candidate (criterion: ridge + 10-NN inner-CV R^2) beats it by more than z = 1 corrected SE
  5. output        the selected features in selection order, then all other features by fused score

Without a prior (or when the name guard routes the names to "no_llm" or "probe"), fusion uses the two data rankings
only with equal weights (1, 1): this is KAFS-data.
"""
import warnings

import numpy as np

from . import consensus, fusion, guard, rankers, select
from .prior import MIN_DISTINCT, elicit


def detect_task(y):
    """"classification" for a 0/1 label with both classes present, else "regression"."""
    y = np.asarray(y, dtype=np.float64).ravel()
    return "classification" if np.array_equal(np.unique(y), [0.0, 1.0]) else "regression"


def stage_a(X, y, seed_key, task):
    """Rank tensor [8 subsamples, 7 rankers, d] as float32 (in rankers.RANKERS order)."""
    rank, _, _, _ = rankers.build(X, y, seed_key, task)
    return rank.astype(np.float32)


def base_pools(r01):
    """{"lgbm_gain", "pru", and each single ranker}: float64 scores [d] (larger = better) from the rank tensor
    [R, 7, d]; "pru" is the MC2 consensus of the six rankers in rankers.CONSENSUS."""
    r01 = np.asarray(r01)
    if r01.ndim != 3 or r01.shape[1] != len(rankers.RANKERS):
        raise ValueError(f"rank tensor of shape {r01.shape}: expected [R, {len(rankers.RANKERS)}, d]")
    single = r01.mean(0)
    pools = {name: np.asarray(single[m], dtype=np.float64) for m, name in enumerate(rankers.RANKERS)}
    idx = [rankers.RANKERS.index(n) for n in rankers.CONSENSUS]
    pools["pru"] = consensus.pagerank_consensus(np.ascontiguousarray(r01[:, idx, :]))
    return pools


def fused_score(pools, prior=None, prior_weight=8.0):
    """Fused score [d]: blend of LightGBM gain, consensus and (if given) the prior with weights (1, 1, prior_weight)."""
    if prior is None:
        return fusion.blend(pools, "lgbm_gain+pru")
    p = dict(pools, llm=np.asarray(prior, dtype=np.float64))
    return fusion.blend(p, "lgbm_gain+pru+llm", weights=[1.0, 1.0, float(prior_weight)])


def anchored_order(X, y, score, inner_seed, pool_size=30, kmax=20, reps=5, z=1.0, knn=10):
    """(order [d], info): anchored forward selection on the top `pool_size` features of `score`, then the rest by score."""
    base = fusion.top(score, len(score))
    m = min(int(pool_size), len(base))
    picks, crit, info = select.greedy_two(X, y, base[:m], min(int(kmax), m), int(inner_seed), int(reps), float(z),
                                          int(knn))
    return select._finish(picks, base), dict(info, crit=[round(float(c), 5) for c in crit])


class KAFS:
    """Feature ranking / selection with an optional LLM prior.

    Parameters
    ----------
    prior_weight : weight of the prior in the rank product (the two data rankings have weight 1). Default 8.
    pool_size, kmax : candidate pool size and number of features chosen by anchored selection. Defaults 30 and 20.
    z : deviation threshold of anchored selection in corrected standard errors (0 disables anchoring). Default 1.
    reps, knn : inner-CV repetitions (of 5 folds) and neighbours of the k-NN criterion. Defaults 5 and 10.
    task : "auto" (0/1 label -> classification, else regression), "classification" or "regression".
    use_guard : apply the name guard; when it routes the names to "no_llm" (or "probe"), the prior is ignored.
    random_state : default seed; fit(seed_key=..., inner_seed=...) reproduces a fold of the study exactly.

    After fit: order_ (all features, best first), route_, used_prior_, task_, info_, feature_names_ (the names as
    str, or None).
    """

    def __init__(self, prior_weight=8.0, pool_size=30, kmax=20, z=1.0, reps=5, knn=10, task="auto", use_guard=True,
                 random_state=0):
        self.prior_weight, self.pool_size, self.kmax, self.z = prior_weight, pool_size, kmax, z
        self.reps, self.knn, self.task, self.use_guard, self.random_state = reps, knn, task, use_guard, random_state

    def fit(self, X, y, feature_names=None, prior=None, seed_key=None, inner_seed=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.ndim != 2 or X.shape[0] != y.shape[0] or not (np.isfinite(X).all() and np.isfinite(y).all()):
            raise ValueError("X must be a finite 2-D array with one row per (finite) y value")
        d = X.shape[1]
        if feature_names is not None:
            feature_names = list(feature_names)                   # any iterable of names, read once
            if len(feature_names) != d:
                raise ValueError(f"feature_names has {len(feature_names)} names for {d} columns")
        self.task_ = detect_task(y) if self.task == "auto" else self.task
        if isinstance(prior, dict):
            if feature_names is None:
                raise ValueError("a prior given as {name: score} needs feature_names")
            prior = np.array([float(prior[n]) for n in feature_names], dtype=np.float64)
        if prior is not None:
            prior = np.asarray(prior, dtype=np.float64)
            if prior.shape != (d,) or not np.isfinite(prior).all():
                raise ValueError("prior must be a finite score per column")
        self.route_ = guard.route(list(feature_names))[0] if (self.use_guard and feature_names is not None) else None
        self.used_prior_ = prior is not None and self.route_ in (None, "fusion")
        seed_key = (int(self.random_state), 0, 0) if seed_key is None else tuple(int(s) for s in seed_key)
        inner_seed = int(self.random_state) if inner_seed is None else int(inner_seed)
        with warnings.catch_warnings():  # LightGBM 4.5.0 (the paper's version) still passes force_all_finite, which
            warnings.filterwarnings("ignore", message="'force_all_finite' was renamed", category=FutureWarning)
            r01 = stage_a(X, y, seed_key, self.task_)             # scikit-learn 1.6 renamed; no effect on the result
        self.pools_ = base_pools(r01)
        score = fused_score(self.pools_, prior if self.used_prior_ else None, self.prior_weight)
        self.order_, self.info_ = anchored_order(X, y, score, inner_seed, self.pool_size, self.kmax, self.reps,
                                                 self.z, self.knn)
        self.fused_score_ = score
        self.feature_names_ = None if feature_names is None else [str(n) for n in feature_names]
        return self

    def selected(self, k):
        """Indices of the k selected features (k <= kmax gives anchored selection's picks in selection order)."""
        return self.order_[:k]

    def selected_names(self, k):
        """Names of the k selected features in selection order (the columns of selected(k)); needs feature_names."""
        if self.feature_names_ is None:
            raise ValueError("fit was called without feature_names; selected(k) gives the column indices")
        return [self.feature_names_[i] for i in self.order_[:k]]

    def transform(self, X, k):
        return np.asarray(X)[:, self.order_[:k]]


def _guard_off(route, what):
    tip = " (map probe identifiers to gene symbols first)" if route == "probe" else ""
    return f"the name guard routed the feature names to {route!r}{tip}: {what} and KAFS ran as KAFS-data (without the LLM)"


def kafs(X, y, feature_names=None, k=10, prior=None, ask=None, domain=None, group1=None, group0=None, target=None,
         kind="tabular", key="kafs", task="auto", random_state=0, details=False, **options):
    """Select k features with KAFS in one call; returns their names in selection order (best first).

    X, y : an (n, d) array or DataFrame without missing values; 0/1 labels (classification) or a continuous target.
    feature_names : one name per column of X (default: the columns of a DataFrame X). The LLM sees only these names
        and the task wording, never data values.
    k : the number of features returned. The first kmax (default 20) come from anchored selection, the rest follow
        the fused score.
    prior : an LLM prior you already have ({name: score 0-100}, e.g. the "mean" of elicit(...) or of load_prior(path),
        or one score per column). The LLM is then not asked, and task wording is ignored with a warning.
    domain, group1, group0, target, kind : the task wording of the prompt (see elicit and build_prompt). Without a
        prior, giving it makes kafs ask the LLM through elicit(names, key, ask=ask, ...). Classification needs domain,
        group1 (the class labelled 1) and group0; regression needs domain and target; kind="breast" (the gene template
        of the study) needs no domain. The LLM is asked only if the name guard routes the names to "fusion" (or with
        use_guard=False).
    ask : how to query the LLM (default: the Claude Code CLI as in the study, which must be installed and logged in;
        see elicit and openai_api).
    key : a label for the task; it seeds the shuffled name order of the queries and names the task in error messages.
    task, random_state, options : passed to KAFS(...); options are prior_weight, pool_size, kmax, z, reps, knn,
        use_guard.
    details : True returns a dict instead: "features" (the names), "indices" (their columns), "route" (of the name
        guard), "used_prior" (bool), "prior" ({name: score} or None), "record" (the elicit record when kafs asked the
        LLM, else None) and "model" (the fitted KAFS).

    Without a prior and without task wording, KAFS runs as KAFS-data (the data rankings only). When the name guard
    switches the LLM off, KAFS runs as KAFS-data and a UserWarning says so. The inputs are checked before the LLM is
    asked. An LLM's replies differ between calls: to reuse a prior, keep the elicit record (details["record"]) and
    pass its "mean" as prior. The result equals KAFS(task=..., random_state=..., **options).fit(X, y,
    feature_names=..., prior=...).selected_names(k) with that prior.
    """
    if feature_names is None:
        if not hasattr(X, "columns"):
            raise ValueError("feature_names is required (one name per column of X)")
        feature_names = X.columns
    orig = list(feature_names)
    names = [str(n) for n in orig]
    X = np.asarray(X, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64).ravel()
    if X.ndim != 2 or X.shape[0] != yv.shape[0] or not (np.isfinite(X).all() and np.isfinite(yv).all()):
        raise ValueError("X must be a finite 2-D array with one row per (finite) y value")
    n, d = X.shape
    if len(names) != d:
        raise ValueError(f"feature_names has {len(names)} names for {d} columns")
    if d < 2:
        raise ValueError(f"need at least 2 columns, got X {X.shape}")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= d:
        raise ValueError(f"k must be an integer from 1 to {d}")
    if task not in ("auto", "classification", "regression"):
        raise ValueError('task must be "auto", "classification" or "regression"')
    task_ = detect_task(yv) if task == "auto" else task
    if task_ == "classification":
        rankers.check_binary(yv)
        rows = sum(int(round(rankers.FRAC_DEFAULT * np.sum(yv == c))) for c in (0.0, 1.0))
    else:
        rows = int(round(rankers.FRAC_DEFAULT * n))
    if rows < 2 * rankers.CV_FOLDS:                    # the rankers run on subsamples of 80% of the rows (per class)
        raise ValueError(f"need at least {2 * rankers.CV_FOLDS} rows in each subsample of 80% of the rows (per class "
                         f"for a 0/1 label); these {n} rows give {rows}")
    model = KAFS(task=task_, random_state=random_state, **options)    # an unknown option fails here, before the LLM
    if isinstance(prior, dict):                                       # keys: the names as given, or as text
        try:
            prior = [float(prior[m] if m in prior else prior[str(m)]) for m in orig]
        except KeyError as e:
            raise ValueError(f"the prior has no score for the feature {e.args[0]!r}") from None
    wording = {"domain": domain, "group1": group1, "group0": group0, "target": target}
    worded = any(v is not None for v in wording.values())
    rec = None
    if prior is not None and worded:
        warnings.warn("a prior was given, so the task wording is ignored and the LLM is not asked", UserWarning,
                      stacklevel=2)
    elif worded:
        if kind not in ("tabular", "breast"):
            raise ValueError('kind must be "tabular" or "breast"')
        if task == "auto" and task_ == "regression" and target is None and (group1 is not None or group0 is not None):
            raise ValueError("y is not a 0/1 label, so it is treated as a regression target: recode y to 0/1 for a "
                             "classification task, or give target=... for a regression task")
        need = ["group1", "group0"] if task_ == "classification" else ["target"]
        need += [] if kind == "breast" else ["domain"]
        missing = [m for m in need if wording[m] is None]
        if missing:
            raise ValueError(f"to ask the LLM for a {task_} task, also give {', '.join(missing)}")
        route = guard.route(names)[0] if model.use_guard else None
        if route in (None, "fusion"):
            if d < MIN_DISTINCT:
                raise ValueError(f"an LLM prior needs at least {MIN_DISTINCT} features")
            rec = elicit(names, key, ask=ask, kind=kind, task=task_, **wording)
            prior = [float(rec["mean"][m]) for m in names]
        else:
            warnings.warn(_guard_off(route, "the LLM was not asked"), UserWarning, stacklevel=2)
    model.fit(X, yv, feature_names=names, prior=prior)
    if prior is not None and not model.used_prior_:
        warnings.warn(_guard_off(model.route_, "the prior was ignored"), UserWarning, stacklevel=2)
    features = model.selected_names(k)
    if not details:
        return features
    pmap = None if prior is None else {m: float(v) for m, v in zip(names, np.asarray(prior, dtype=np.float64))}
    return {"features": features, "indices": [int(i) for i in model.selected(k)], "route": model.route_,
            "used_prior": model.used_prior_, "prior": pmap, "record": rec, "model": model}
