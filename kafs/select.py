"""Anchored forward selection inside the candidate pool (Section 2.6, Eqs. 5-9 of the paper).

Criterion Q(S) = (R2_ridge(S) + R2_10NN(S)) / 2, each the inner-CV R^2 of the centred target (reps x INNER folds,
columns standardised inside each inner training part, validation columns clipped to the training range), pooled
within a repetition and averaged over repetitions. Selection runs min(kmax, |pool|) steps without early stopping.
At each step, the next pool feature is selected unless the best candidate beats it by more than z Nadeau-Bengio
corrected standard errors of the per-part differences (deviate).
"""
import numpy as np

INNER = 5

RIDGE_ALPHA = 1.0


def _cv_parts(X, y, cand, seed):
    from sklearn.model_selection import KFold
    parts = []
    for tr, va in KFold(INNER, shuffle=True, random_state=seed).split(X):
        A = X[np.ix_(tr, cand)]
        mu, sd = A.mean(0), A.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        Ztr = (A - mu) / sd
        Zva = (np.clip(X[np.ix_(va, cand)], A.min(0), A.max(0)) - mu) / sd
        ym = y[tr].mean()
        parts.append({"G": Ztr.T @ Ztr, "c": Ztr.T @ (y[tr] - ym), "Zva": Zva, "res0": y[va] - ym})
    return parts, sum(float((p["res0"] ** 2).sum()) for p in parts)


def _crit(parts, sst, S):
    sse = 0.0
    for p in parts:
        b = np.linalg.solve(p["G"][np.ix_(S, S)] + RIDGE_ALPHA * np.eye(len(S)), p["c"][S])
        sse += float(((p["res0"] - p["Zva"][:, S] @ b) ** 2).sum())
    return 1.0 - sse / sst if sst > 0 else 0.0


def part_r2(sets, S):
    """[J] validation R^2 of the ridge fit on the columns S, one value per inner validation part of every split."""
    out = []
    for parts, _ in sets:
        for p in parts:
            if not len(S):                                    # no feature: the training mean, R^2 = 0
                out.append(0.0)
                continue
            b = np.linalg.solve(p["G"][np.ix_(S, S)] + RIDGE_ALPHA * np.eye(len(S)), p["c"][S])
            sse = float(((p["res0"] - p["Zva"][:, S] @ b) ** 2).sum())
            sst = float((p["res0"] ** 2).sum())
            out.append(1.0 - sse / sst if sst > 0 else 0.0)
    return np.asarray(out)


def deviate(d, z):
    """True if the mean of the paired differences d is above z Nadeau-Bengio corrected standard errors (Eq. 9)."""
    J = len(d)
    se = float(np.sqrt((1.0 / J + 1.0 / (INNER - 1)) * d.var(ddof=1))) if J > 1 else 0.0
    return bool(d.mean() > z * se)


def knn_parts(X, y, cand, seed):
    """Inner-CV parts matching _cv_parts for the k-NN learner, tracking cumulative squared distances D."""
    from sklearn.model_selection import KFold
    parts = []
    for tr, va in KFold(INNER, shuffle=True, random_state=seed).split(X):
        B = X[np.ix_(tr, cand)]
        mu, sd = B.mean(0), B.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        ym = y[tr].mean()
        res0 = y[va] - ym
        parts.append({"Ztr": ((B - mu) / sd).astype(np.float32),
                      "Zva": ((np.clip(X[np.ix_(va, cand)], B.min(0), B.max(0)) - mu) / sd).astype(np.float32),
                      "yc": y[tr] - ym, "res0": res0,
                      "D": np.zeros((len(va), len(tr)), dtype=np.float32)})
    return parts


def _term(p, j):
    return (p["Zva"][:, j][:, None] - p["Ztr"][:, j][None, :]) ** 2


def knn_sse(p, j, k):
    """Validation SSE of the k-NN prediction on the features (picked so far + candidate j) in the inner part p."""
    D = p["D"] + _term(p, j)
    kk = min(int(k), D.shape[1])
    kth = np.partition(D, kk - 1, axis=1)[:, kk - 1]
    near = D <= kth[:, None]                                   # the k nearest and every row tied with the k-th
    pred = (near @ p["yc"]) / near.sum(1)
    return float(((p["res0"] - pred) ** 2).sum())


def greedy_two(X, y, cand, kmax, seed, reps=5, z=1.0, knn=10):
    """Anchored forward selection inside `cand` (in pool order). Returns (picks, criterion history, info)."""
    cand = [int(c) for c in cand]
    seeds = [int((seed + 7919 * i) % (2 ** 31)) for i in range(reps)]
    sets = [_cv_parts(X, y, cand, s) for s in seeds]
    kp = [p for s in seeds for p in knn_parts(X, y, cand, s)]
    rp = [p for parts, _ in sets for p in parts]
    if not all(np.array_equal(a["res0"], b["res0"]) and np.array_equal(a["Zva"], b["Zva"].astype(np.float32))
               for a, b in zip(kp, rp)):
        raise ValueError("the k-NN parts are not the inner parts of the ridge criterion")
    sst = np.array([float((p["res0"] ** 2).sum()) for p in rp])              # [J]
    ok = sst > 0
    J = len(rp)

    def ridge(S):
        return float(np.mean([_crit(parts, t, S) for parts, t in sets]))

    def part_k(sse):                                           # per-part R^2 from the per-part SSE
        return np.where(ok, 1.0 - sse / np.where(ok, sst, 1.0), 0.0)

    def pooled_k(sse):                                         # pooled over the parts of a split, mean over splits
        s, t = sse.reshape(reps, INNER).sum(1), sst.reshape(reps, INNER).sum(1)
        return float(np.mean(np.where(t > 0, 1.0 - s / np.where(t > 0, t, 1.0), 0.0)))

    def parts_of(S, sse):
        return 0.5 * (part_r2(sets, S) + part_k(sse))

    picks, hist, left, acc, ref = [], [], list(range(len(cand))), 0, 0
    cur = {"r": 0.0, "k": 0.0}
    while left and len(picks) < kmax:
        rv = [ridge(picks + [j]) for j in left]
        ks = [np.array([knn_sse(p, j, knn) for p in kp]) for j in left]
        kv = [pooled_k(s) for s in ks]
        vals = np.array([0.5 * (r + v) for r, v in zip(rv, kv)])
        i = int(np.argmax(vals))                              # first maximum: ties go to the earlier candidate
        if z > 0 and i != 0:
            alt = parts_of(picks + [left[0]], ks[0])
            if deviate(parts_of(picks + [left[i]], ks[i]) - alt, z):
                acc += 1
            else:
                ref += 1
                i = 0
        j = left.pop(i)
        picks.append(j)
        hist.append(float(vals[i]))
        cur = {"r": rv[i], "k": kv[i]}
        for p in kp:
            p["D"] += _term(p, j)
    info = {"n_greedy": len(picks), "dev_accepted": acc, "dev_refused": ref, "J": J,
            "crit_ridge": round(float(cur["r"]), 5), "crit_knn": round(float(cur["k"]), 5)}
    return [cand[j] for j in picks], hist, info


def _finish(first, base):
    order, seen = [], set()
    for part in (first, base):
        for i in part:
            i = int(i)
            if i not in seen:
                seen.add(i)
                order.append(i)
    return np.asarray(order, dtype=np.int64)
