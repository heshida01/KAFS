"""The one-call function kafs() and KAFS.selected_names(): names out, the same features as the two-step use (elicit,
then KAFS().fit), inputs checked before any LLM call. No outside service is called: the LLM is a stand-in function."""
import json
import os
import re
import warnings

import numpy as np
import pytest

import kafs
from kafs import KAFS, elicit, rankers

NAMES = ["age", "albumin", "bilirubin", "creatinine", "glucose", "lactate", "platelets", "sodium", "urea", "wbc",
         "heart rate", "temperature"]
GENES = ["ESR1", "ERBB2", "MKI67", "PGR", "GATA3", "FOXA1", "TP53", "BRCA1", "KRT5", "EGFR", "AURKA", "CCNB1"]
CLS = dict(domain="adult patients", group1="cases", group0="controls")
REG = dict(domain="adult patients", target="length of stay")
LGBM_MSG = "'force_all_finite' was renamed to 'ensure_all_finite' in 1.6 and will be removed in 1.8."


def _data(task, n=60, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(NAMES)))
    lin = X[:, 0] - X[:, 1] + 0.5 * X[:, 2] + rng.normal(scale=0.5, size=n)
    y = (lin > np.median(lin)).astype(float) if task == "classification" else lin
    return X, y


def _llm(calls, names=NAMES, marker="Features: "):
    """A stand-in LLM: scores every name listed in the prompt (later names score higher)."""
    upper = [m.upper() for m in names]

    def ask(system, prompt):
        calls.append(prompt)
        listed = prompt.split(marker)[1].split(", ")
        return json.dumps({m: 5 + 7 * upper.index(m.upper()) for m in listed})
    return ask


def _never(system, prompt):
    raise AssertionError("the LLM must not be asked")


def test_selected_names_are_the_selected_columns():
    X, y = _data("classification")
    m = KAFS().fit(X, y, feature_names=np.array(NAMES))
    assert m.selected_names(5) == [NAMES[i] for i in m.selected(5)]
    assert all(type(n) is str for n in m.selected_names(len(NAMES)))
    assert KAFS().fit(X, y, feature_names=(n for n in NAMES)).selected_names(5) == m.selected_names(5)  # generator
    with pytest.raises(ValueError):
        KAFS().fit(X, y).selected_names(3)                # fitted without names
    with pytest.raises(ValueError):
        KAFS().fit(X, y, feature_names=NAMES[:-1])        # one name short


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_kafs_without_llm_equals_two_steps(task):
    X, y = _data(task, seed=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = kafs.kafs(X, y, NAMES, k=5, ask=_never)
    assert not [w for w in caught if issubclass(w.category, UserWarning) and "name guard" in str(w.message)]
    assert got == KAFS().fit(X, y, feature_names=NAMES).selected_names(5)


@pytest.mark.parametrize("task, wording", [("classification", CLS), ("regression", REG)])
def test_kafs_with_llm_equals_two_steps(task, wording):
    X, y = _data(task, seed=2)
    calls = []
    out = kafs.kafs(X, y, NAMES, k=5, ask=_llm(calls), details=True, **wording)
    assert len(calls) == 3 and out["used_prior"] and out["route"] == "fusion"
    rec = elicit(NAMES, "kafs", ask=_llm([]), kind="tabular", task=task, **wording)
    assert out["record"] == rec and out["prior"] == {m: float(rec["mean"][m]) for m in NAMES}
    two_steps = KAFS().fit(X, y, feature_names=NAMES, prior=rec["mean"])
    assert out["features"] == two_steps.selected_names(5)
    assert out["indices"] == [int(i) for i in two_steps.selected(5)]
    assert kafs.kafs(X, y, NAMES, k=5, prior=rec["mean"], ask=_never) == out["features"]
    arr = np.array([rec["mean"][m] for m in NAMES])
    assert kafs.kafs(X, y, NAMES, k=5, prior=arr, ask=_never) == out["features"]


def test_kafs_gene_template_and_use_guard_off():
    X, y = _data("classification", seed=6)
    calls = []
    got = kafs.kafs(X, y, GENES, k=4, kind="breast", group1="ER-negative", group0="ER-positive",
                    ask=_llm(calls, GENES, "Genes: "))
    assert len(calls) == 3 and "Genes: " in calls[0]
    rec = elicit(GENES, "kafs", ask=_llm([], GENES, "Genes: "), kind="breast", task="classification",
                 group1="ER-negative", group0="ER-positive")
    assert got == KAFS().fit(X, y, feature_names=GENES, prior=rec["mean"]).selected_names(4)
    codes = [f"V{i + 1}" for i in range(len(NAMES))]
    calls = []
    out = kafs.kafs(X, y, codes, k=4, use_guard=False, ask=_llm(calls, codes), details=True, **CLS)
    assert len(calls) == 3 and out["route"] is None and out["used_prior"]


def test_kafs_does_not_ask_the_llm_when_the_guard_or_a_prior_says_no():
    X, y = _data("classification", seed=3)
    codes = [f"V{i + 1}" for i in range(len(NAMES))]
    with pytest.warns(UserWarning, match="no_llm"):
        got = kafs.kafs(X, y, codes, k=5, ask=_never, **CLS)
    assert got == KAFS().fit(X, y, feature_names=codes).selected_names(5)
    with pytest.warns(UserWarning, match="prior was ignored"):
        kafs.kafs(X, y, codes, k=5, prior=np.arange(len(codes), dtype=float))
    pri = {m: 5 + 7 * i for i, m in enumerate(NAMES)}
    with pytest.warns(UserWarning, match="wording is ignored"):
        got = kafs.kafs(X, y, NAMES, k=5, prior=pri, ask=_never, **CLS)
    assert got == KAFS().fit(X, y, feature_names=NAMES, prior=pri).selected_names(5)


def test_kafs_takes_pandas_input():
    pd = pytest.importorskip("pandas")
    X, y = _data("classification", seed=7)
    df = pd.DataFrame(X, columns=NAMES)
    ys = pd.Series(y, index=np.arange(len(y))[::-1])      # the index is ignored: rows are matched by position
    got = kafs.kafs(df, ys, k=np.int64(5))               # names from the columns
    assert got == KAFS().fit(X, y, feature_names=NAMES).selected_names(5)
    assert kafs.kafs(df, ys, df.columns, k=5) == got


def test_kafs_checks_its_inputs_before_asking_the_llm():
    X, y = _data("classification", seed=4)
    for bad in (dict(k=0), dict(k=len(NAMES) + 1), dict(k=2.5), dict(k=True)):
        with pytest.raises(ValueError, match="k must be"):
            kafs.kafs(X, y, NAMES, ask=_never, **CLS, **bad)
    Xn = X.copy()
    Xn[0, 0] = np.nan
    bad_calls = [
        (ValueError, "names for", dict(X=X, y=y, feature_names=NAMES[:-1])),
        (ValueError, "finite 2-D", dict(X=Xn, y=y, feature_names=NAMES)),
        (ValueError, "finite 2-D", dict(X=X, y=y[:-1], feature_names=NAMES)),
        (ValueError, "these 8 rows give 6", dict(X=X[:8], y=np.tile([0.0, 1.0], 4), feature_names=NAMES)),
        (ValueError, "these 10 rows give 8", dict(X=X[:10], y=np.tile([0.0, 1.0], 5), feature_names=NAMES)),
        (ValueError, "these 11 rows give 9", dict(X=X[:11], y=np.linspace(0, 1, 11), feature_names=NAMES)),
        (ValueError, "0/1 label", dict(X=X, y=y + 1, feature_names=NAMES, task="classification")),
        (ValueError, "not a 0/1 label", dict(X=X, y=y + 1, feature_names=NAMES)),
        (ValueError, "at least 5 features", dict(X=X[:, :4], y=y, feature_names=NAMES[:4])),
        (ValueError, 'kind must be', dict(X=X, y=y, feature_names=NAMES, kind="Breast")),
        (ValueError, "feature_names is required", dict(X=X, y=y)),
        (TypeError, "prior_wieght", dict(X=X, y=y, feature_names=NAMES, prior_wieght=3)),
    ]
    for err, msg, kw in bad_calls:
        with pytest.raises(err, match=msg):
            kafs.kafs(k=3, ask=_never, **CLS, **kw)
    with pytest.raises(ValueError, match="group1, group0"):
        kafs.kafs(X, y, NAMES, k=3, ask=_never, domain="adult patients")
    with pytest.raises(ValueError, match="also give target"):
        kafs.kafs(X, np.linspace(0, 1, len(y)), NAMES, k=3, ask=_never, domain="adult patients")
    with pytest.warns(UserWarning, match="no_llm"):     # 4 coded names: the guard decides before the size check
        kafs.kafs(X[:, :4], y, ["V1", "V2", "V3", "V4"], k=2, ask=_never, **CLS)
    with pytest.raises(ValueError, match="no score for the feature 'urea'"):
        kafs.kafs(X, y, NAMES, k=3, prior={m: 1.0 for m in NAMES if m != "urea"})


def test_lightgbm_force_all_finite_warning_is_hidden_and_others_are_not(monkeypatch):
    """LightGBM 4.5.0 makes scikit-learn >= 1.6 warn once per subsample; KAFS hides exactly that warning."""
    X, y = _data("classification", seed=5)
    orig = rankers.FUNCS_CLS["lgbm_gain"]

    def noisy(text):
        def f(*a, **kw):
            warnings.warn(text, FutureWarning)
            return orig(*a, **kw)
        return f

    monkeypatch.setitem(rankers.FUNCS_CLS, "lgbm_gain", noisy(LGBM_MSG))
    for run in (lambda: kafs.kafs(X, y, NAMES, k=3), lambda: KAFS().fit(X, y)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run()
        assert not [w for w in caught if "force_all_finite" in str(w.message)]
    monkeypatch.setitem(rankers.FUNCS_CLS, "lgbm_gain", noisy("some other FutureWarning"))
    with pytest.warns(FutureWarning, match="some other"):
        kafs.kafs(X, y, NAMES, k=3)


def _pinned():
    import lightgbm
    import scipy
    import sklearn
    g = np.load(os.path.join(os.path.dirname(__file__), "data", "golden.npz"), allow_pickle=False)
    want = json.loads(str(g["meta"]))["versions"]
    have = {"numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "lightgbm": lightgbm.__version__}
    return all(want[k] == v for k, v in have.items())


@pytest.mark.skipif(not _pinned(), reason="the README output was made with the pinned library versions")
def test_readme_quick_start_prints_what_the_readme_shows(capsys):
    with open(os.path.join(os.path.dirname(__file__), os.pardir, "README.md"), encoding="utf-8") as fh:
        qs = fh.read().split("## Quick start", 1)[1]
    code = re.search(r"```python\n(.*?)```", qs, re.S).group(1)
    shown = re.search(r"\nOutput[^\n]*\n\n```\n(.*?)```", qs, re.S).group(1)
    exec(compile(code, "README quick start", "exec"), {"__name__": "__main__"})
    assert capsys.readouterr().out == shown
