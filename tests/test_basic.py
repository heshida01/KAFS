"""Behaviour tests that hold for any library version."""
import json
import os

import numpy as np
import pytest

import kafs
from kafs import fusion, guard, prior, select


def _data(task, n=60, d=30, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    lin = X[:, 0] - X[:, 1] + 0.5 * X[:, 2] + rng.normal(scale=0.5, size=n)
    y = (lin > np.median(lin)).astype(float) if task == "classification" else lin
    return X, y


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_order_is_permutation_and_task_detected(task):
    X, y = _data(task)
    m = kafs.KAFS().fit(X, y)
    assert m.task_ == task
    assert sorted(m.order_.tolist()) == list(range(X.shape[1]))
    assert len(m.selected(5)) == 5 and m.transform(X, 3).shape == (X.shape[0], 3)


def test_constant_prior_equals_data_only_pipeline():
    """A constant prior preserves the KAFS-data feature ordering."""
    X, y = _data("regression", seed=1)
    c = kafs.KAFS().fit(X, y)
    k = kafs.KAFS().fit(X, y, prior=np.full(X.shape[1], 50.0))
    assert np.array_equal(c.order_, k.order_)


def test_guard_routes_code_names_to_no_llm_and_ignores_prior():
    X, y = _data("regression", seed=2)
    names = [f"V{i + 1}" for i in range(X.shape[1])]
    assert guard.route(names)[0] == "no_llm"
    pri = np.random.default_rng(3).integers(0, 100, X.shape[1]).astype(float)
    m = kafs.KAFS().fit(X, y, feature_names=names, prior=pri)
    assert m.route_ == "no_llm" and not m.used_prior_
    assert np.array_equal(m.order_, kafs.KAFS().fit(X, y).order_)


def test_guard_semantic_and_probe_names():
    assert guard.route(["age", "bmi", "blood_pressure", "glucose"])[0] == "fusion"
    assert guard.route(["1007_s_at", "1053_at", "117_at", "121_at"])[0] == "probe"


def test_prior_dict_needs_names_and_is_aligned():
    X, y = _data("classification", seed=4)
    names = [f"gene{chr(97 + i % 26)}{i // 26}" for i in range(X.shape[1])]
    scores = {n: float(i % 7) for i, n in enumerate(names)}
    with pytest.raises(ValueError):
        kafs.KAFS().fit(X, y, prior=scores)
    a = kafs.KAFS(use_guard=False).fit(X, y, feature_names=names, prior=scores)
    b = kafs.KAFS(use_guard=False).fit(X, y, prior=np.array([scores[n] for n in names]))
    assert np.array_equal(a.order_, b.order_)


def test_mean_rule():
    per_rep = {"0": {"a": 10, "b": 20}, "1": {"a": 30}, "2": {"a": 50, "b": 40}}
    m = prior.mean_rule(per_rep, ["a", "b", "c"])
    assert m == {"a": 30.0, "b": 30.0, "c": 30.0}           # c: median of all scores (10, 20, 30, 50, 40)


def test_blend_is_weighted_rank_product():
    pools = {"a": np.array([3.0, 2.0, 1.0]), "b": np.array([1.0, 2.0, 3.0])}
    s = fusion.blend(pools, "a+b", weights=[1.0, 1.0])
    assert np.allclose(s, s[::-1])                            # symmetric rankings -> symmetric fused score
    s8 = fusion.blend(pools, "a+b", weights=[8.0, 1.0])
    assert fusion.top(s8, 3)[0] == 0                          # the heavier ranking decides the first feature


def test_deviation_test():
    assert not select.deviate(np.zeros(25), 1.0)
    assert select.deviate(np.full(25, 0.1) + np.linspace(-1e-3, 1e-3, 25), 1.0)


def test_build_prompt_templates():
    s, p = prior.build_prompt(["x", "y"], kind="tabular", task="regression", domain="houses", target="the price")
    assert "predict the price" in p and "distinguish" not in p
    s, p = prior.build_prompt(["brca1"], kind="breast", task="classification", group1="A", group0="B")
    assert "distinguish A from B" in p and "BRCA1" in p


def test_released_priors_and_task_manifests():
    """Every released prior matches its task manifest, passes load_prior and routes to fusion."""
    root = os.path.join(os.path.dirname(__file__), os.pardir, "priors")
    for kind, expected_n in (("classification", 34), ("regression", 8)):
        folder = os.path.join(root, kind)
        with open(os.path.join(folder, "tasks.json")) as fh:
            tasks = json.load(fh)
        pfiles = sorted(f[:-9] for f in os.listdir(folder) if f.endswith(".llm.json"))
        assert len(tasks) == expected_n and sorted(tasks) == pfiles
        for task_key, spec in tasks.items():
            names = spec["names"]
            assert guard.route(names)[0] == "fusion", (kind, task_key)
            rec = prior.load_prior(os.path.join(folder, f"{task_key}.llm.json"))
            assert rec["key"] == task_key and len(rec["per_rep"]) == 3
            vec = prior.prior_vector(rec, names)
            assert vec.shape == (len(names),)
