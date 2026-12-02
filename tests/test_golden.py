"""Reference-output tests against stored fixtures from the paper's implementation.

tests/data/golden.npz and tests/data/golden_v2.npz store synthetic benchmark inputs and reference outputs produced
with numpy 2.2.6, scipy 1.17.1, scikit-learn 1.7.2 and LightGBM 4.5.0. Rank tensors, consensus pools and all discrete
feature orderings must match exactly; fused log-product scores allow a 1e-14 tolerance for 1-2 ULP cross-platform
libm log() differences. Skipped outside the pinned library versions.
"""
import json
import os

import numpy as np
import pytest

import kafs
from kafs import fusion

DATA = os.path.join(os.path.dirname(__file__), "data", "golden.npz")
G = np.load(DATA, allow_pickle=False)
META = json.loads(str(G["meta"]))
V2 = np.load(os.path.join(os.path.dirname(__file__), "data", "golden_v2.npz"), allow_pickle=False)
META2 = json.loads(str(V2["meta"]))


def _installed():
    import lightgbm
    import scipy
    import sklearn
    return {"numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "lightgbm": lightgbm.__version__}


PINNED = {k: META["versions"][k] for k in ("numpy", "scipy", "sklearn", "lightgbm")}
pytestmark = pytest.mark.skipif(_installed() != PINNED, reason=f"golden outputs need {PINNED}")
STEP3 = ":30:r5-a10-avg10-go"


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_golden(task):
    p = task[:3]
    X, y, prior, perm = G[f"{p}_X"], G[f"{p}_y"], G[f"{p}_prior"], G[f"{p}_perm"]
    seed_key, inner = tuple(int(s) for s in G[f"{p}_seed_key"]), int(G[f"{p}_inner"])
    r01 = kafs.stage_a(X, y, seed_key, task)
    assert r01.dtype == np.float32 and r01.shape[1] == len(kafs.rankers.RANKERS) == 7
    assert np.array_equal(r01, np.ascontiguousarray(G[f"{p}_r01"][:, kafs.rankers.KEEP, :]))
    pools = kafs.base_pools(r01)
    for name in ("lgbm_gain", "lasso_cv", "f_regression"):              # unchanged since 1.x
        assert np.array_equal(pools[name], G[f"{p}_pool_{name}"]), name
    assert np.array_equal(pools["pru"], V2[f"{p}_pool_pru"])           # the 2.0 consensus
    assert not np.array_equal(pools["pru"], G[f"{p}_pool_pru"])
    # keys as stored in the reference fixtures ("C" = KAFS-data)
    fused = {"C": kafs.fused_score(pools), "w8llm": kafs.fused_score(pools, prior, 8.0),
             "w1llm": kafs.fused_score(pools, prior, 1.0), "w8llmsh": kafs.fused_score(pools, prior[perm], 8.0)}
    for name, v in fused.items():
        # libm log() can differ by 1-2 ULPs across OS/CPU architectures; discrete orders below must match exactly
        assert np.allclose(v, V2[f"{p}_pool_{name}"], rtol=0.0, atol=1e-14), name
    d = X.shape[1]
    orders = {"P:lgbm_gain": fusion.top(pools["lgbm_gain"], d), "P:lasso_cv": fusion.top(pools["lasso_cv"], d),
              "P:f_regression": fusion.top(pools["f_regression"], d), "P:llm": fusion.top(prior, d)}
    for arm, score in (("K:lgbm_gain+pru", fused["C"]), ("K:w8llm", fused["w8llm"]), ("K:w1llm", fused["w1llm"]),
                       ("K:w8llmsh", fused["w8llmsh"])):
        orders[arm + STEP3] = kafs.anchored_order(X, y, score, inner)[0]
    assert set(orders) == set(META[task]["arms"])
    assert {a for a in orders if a.startswith("K:")} == set(META2[task]["arms"])
    for arm, order in orders.items():
        ref = V2 if arm.startswith("K:") else G                            # comparator orders: unchanged since 1.x
        assert np.array_equal(np.asarray(order), ref[f"{p}_order_{arm}"]), arm


def test_class_api_equals_golden_kafs():
    """KAFS().fit(...) with the reference seeds reproduces the stored KAFS and KAFS-data orders."""
    for task in ("classification", "regression"):
        p = task[:3]
        X, y, prior = G[f"{p}_X"], G[f"{p}_y"], G[f"{p}_prior"]
        seed_key, inner = tuple(int(s) for s in G[f"{p}_seed_key"]), int(G[f"{p}_inner"])
        m = kafs.KAFS().fit(X, y, prior=prior, seed_key=seed_key, inner_seed=inner)
        assert m.task_ == task and m.used_prior_
        assert np.array_equal(m.order_, V2[f"{p}_order_K:w8llm{STEP3}"])
        c = kafs.KAFS().fit(X, y, seed_key=seed_key, inner_seed=inner)
        assert np.array_equal(c.order_, V2[f"{p}_order_K:lgbm_gain+pru{STEP3}"])
