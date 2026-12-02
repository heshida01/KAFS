# KAFS

**KAFS (Knowledge-Anchored Feature Selection)** ranks and selects features of a tabular data set by anchoring
data-driven rankings with a prior that a large language model (LLM) produces from the **feature names alone**. It is
designed for small-sample cohorts, where rankings from data alone can be unstable. The LLM never sees any data values.
When the feature names carry no semantic meaning, a deterministic name guard disables the LLM and KAFS falls back to
its data-only variant (**KAFS-data**).

A web server is available at <http://112.124.26.17:5000/KAFS/Webserver>. This repository provides the final KAFS
software package, task definitions and elicited Claude Opus priors (not the full experimental benchmark or tuning
harness).

## Method overview

All data-driven steps use the training rows only:

1. **Name guard.** Deterministic heuristic that disables the LLM when feature names are generic codes (`f1`, `V3`, …),
   low-stem numbered names, or probe/accession identifiers, falling back to **KAFS-data**.
2. **LLM prior.** Prompts an LLM three times with the task description and feature names in different random orders
   (0–100 integer scores per feature), taking the mean across replies (or the overall median if a name is missing).
3. **Data-driven rankings.** Runs seven base rankers (F statistic, 3-NN mutual information, MRMD, LightGBM total split
   gain, LASSO, elastic net and ridge) on eight 80% subsamples of the training rows, producing two summaries:
   - the mean LightGBM-gain ranking;
   - a damped MC2 Markov-chain consensus over the 48 lists of the six other rankers.
4. **Weighted rank fusion.** Combines LightGBM gain, the MC2 consensus and the LLM prior by a weighted geometric rank
   product with weights `1 : 1 : 8` (or `1 : 1` for KAFS-data). The top 30 features form the candidate pool.
5. **Anchored forward selection.** Selects up to 20 features in pool order, departing to the best challenger only when
   its inner 5 × 5 cross-validation score (mean R² of ridge regression and 10-nearest neighbours) beats the next pool
   feature by more than one Nadeau–Bengio corrected standard error. Remaining features follow in fused-score order.

The method supports binary classification (`0`/`1` labels) and continuous regression. With the default `task="auto"`, a
target is treated as binary classification only if its unique values are exactly `0` and `1`; recode other binary
encodings (such as `1`/`2` or `-1`/`1`) to `0`/`1`. `X` and `y` must not contain missing or non-finite values. If
`d < 30`, the candidate pool contains all `d` features; if `d < 20`, anchored selection runs `d` steps.

## Install

```bash
conda env create -f environment.yml      # Python 3.13 with the pinned versions used in the paper
conda activate kafs
pytest tests                             # includes reference feature-order and prior-manifest checks
```

Or install into an existing Python ≥ 3.11 environment (`scikit-learn >= 1.7` is required):

```bash
pip install -e .
```

The paper's experiments used `numpy 2.2.6`, `scipy 1.17.1`, `scikit-learn 1.7.2`, `lightgbm 4.5.0`,
`threadpoolctl 3.6.0` and `joblib 1.5.3`. Newer versions run normally, though base-ranker scores can differ slightly;
exact feature-order reproduction against the stored reference fixtures requires the pinned versions and single-threaded
BLAS (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`). Floating-point `log()` values can still differ
by 1–2 ULPs across OS/CPU architectures.

## Quick start

```python
from sklearn.datasets import load_breast_cancer
from kafs import kafs

data = load_breast_cancer()              # 569 breast masses, 30 named features; y = 1 benign, 0 malignant
X, y, names = data.data, data.target, list(data.feature_names)

top10 = kafs(X, y, names, k=10)          # KAFS-data: data rankings only
print(top10)
```

Output (about 9 s, with the pinned versions of the Install section):

```
['mean concave points', 'worst radius', 'worst texture', 'worst concave points', 'worst area', 'worst perimeter', 'area error', 'radius error', 'worst concavity', 'worst smoothness']
```

`kafs()` returns the names of the top `k` selected features in selection order (best first). `X` is an `(n, d)` numeric
array (or a pandas DataFrame when `pandas` is installed; `kafs(df, y, k=10)` reads column names automatically) without
missing values.

To include an LLM prior, provide the task wording. Only the feature names and this wording are sent to the LLM. By
default `kafs` calls the Claude Code CLI (`claude -p --model opus`); any other LLM can be used via `ask=...` (see
[Getting the prior](#getting-the-prior)):

```python
top10 = kafs(X, y, names, k=10,
             domain="breast masses described by cell-nucleus features of fine-needle aspirate images",
             group1="benign masses", group0="malignant masses")   # group1 is the class labelled 1
```

For regression tasks, pass `target="..."` instead of `group1` and `group0`. When feature names lack semantic meaning
(`f1`, `V2`, …), the name guard disables the LLM and runs KAFS-data with a warning.

To retain both the elicited prior and the fitted model, run the two steps separately:

```python
from kafs import KAFS, elicit

rec = elicit(names, key="breast_masses", kind="tabular", task="classification",
             domain="breast masses described by cell-nucleus features of fine-needle aspirate images",
             group1="benign masses", group0="malignant masses")
model = KAFS().fit(X, y, feature_names=names, prior=rec["mean"])
print(model.selected_names(10))          # selected feature names, best first
print(model.selected(10))                # column indices
print(model.route_, model.used_prior_)   # name-guard route ("fusion", "no_llm" or "probe")
```

Calling `kafs(..., details=True)` returns a dictionary with `features`, `indices`, `route`, `used_prior`, `prior`,
`record` and `model`.

### Main options

`KAFS(...)` and `kafs(...)` accept:

| Option | Default | Meaning |
|---|---|---|
| `prior_weight` | `8.0` | Weight of the LLM prior in rank fusion (data rankings have weight `1`) |
| `pool_size` | `30` | Candidate pool size |
| `kmax` | `20` | Number of anchored forward selection steps |
| `z` | `1.0` | Deviation threshold in Nadeau–Bengio corrected standard errors (`0` disables anchoring, giving greedy selection) |
| `task` | `"auto"` | `"auto"`, `"classification"` or `"regression"` |
| `use_guard` | `True` | Apply the deterministic name guard |
| `reps` | `5` | Repetitions of inner 5-fold cross-validation in anchored selection |
| `knn` | `10` | Neighbour count for the k-NN learner in anchored selection |
| `random_state` | `0` | Seed used when `seed_key` and `inner_seed` are not given |

## Getting the prior

`kafs.prior` implements the prompt templates and elicitation rules described in Section 2.3 of the paper:

- three queries per task with all feature names in different random orders;
- integer scores in `[0, 100]` per feature;
- mean over replies that scored a name, or the overall median if no reply scored it;
- replies missing > 2% of names are re-queried (up to 3 total attempts per repetition); at least 2 valid replies and ≥ 5 distinct mean scores are required.

```python
import json
from kafs import elicit, kafs, load_prior, openai_api

# Use one of the 42 released Claude Opus priors from this repository
rec = load_prior("priors/classification/er.llm.json")
top10 = kafs(X, y, names, k=10, prior=rec["mean"])

# Or elicit and save a new prior using any OpenAI-compatible chat-completions API
ask = openai_api("MODEL_NAME", base_url="https://api.example.com/v1")
rec = elicit(names, key="my_task", ask=ask, kind="tabular", task="classification",
             domain="adult patients described by routine blood tests",
             group1="patients with sepsis", group0="patients without sepsis")
with open("prior_my_task.json", "w") as fh:
    json.dump(rec, fh)
```

`ask` can also be any callable `ask(system, prompt) -> str` (or `(str, model_name)`). `openai_api` reads
`$OPENAI_BASE_URL` (default `https://api.openai.com/v1`) and `$OPENAI_API_KEY` unless passed explicitly, does not
follow redirects, and redacts keys in error messages and stored model names.

Stored prior files in `priors/` are JSON objects containing `key`, `mean`, `per_rep` (parsed per-reply scores),
`missing_per_rep` and `model_ids`.

## Repository layout

```text
kafs/        Core package (rankers, consensus, fusion, anchored selection, name guard, LLM prior, API)
priors/      Task definitions and elicited Claude Opus priors (34 classification + 8 regression tasks)
tests/       Unit, API, backend, prior-manifest and reference-order tests
```

## Public data sets and sources

All benchmark data sets evaluated in the paper (**34 classification tasks across 12 cohorts** and **8 regression tasks
across 7 cohorts**) are publicly available from their original sources and are **not redistributed in this repository**.
Task definitions (task wording and full prepared feature lists prior to subsample-level constant-column filtering) are
stored in `priors/classification/tasks.json` and `priors/regression/tasks.json`.

| Source | Prepared features (`d`)* | Classification tasks | Regression tasks | Reference & public URL |
|---|---|---|---|---|
| METABRIC breast cancer (1 904 patients) | 489 mRNA z-scores | 22 | – | Curtis et al. (2012); Pereira et al. (2016) — Kaggle copy `METABRIC_RNA_Mutation.csv` ([Kaggle](https://www.kaggle.com/datasets/raghadalharbi/breast-cancer-gene-expression-profiles-metabric); study also at [cBioPortal](https://www.cbioportal.org/study/summary?id=brca_metabric)) |
| OpenML classification | 48–108 | 7 | – | Vanschoren et al. (2013) — [OpenML](https://www.openml.org/) (data IDs below) |
| OpenML-CTR23 regression | 24–42 | – | 5 | Fischer et al. (2023) — [OpenML](https://www.openml.org/) (data IDs below; capped at 2 000 rows) |
| MicrobiomeHD (*C. difficile* `cdi_schubert`; HIV `hiv_noguerajulian`) | 252; 284 genera | 2 | – | Duvallet et al. (2017), Schubert et al. (2014), Noguera-Julian et al. (2016) — [Zenodo 569601](https://zenodo.org/records/569601) |
| SUPPORT2 | 49 prepared columns (numeric + one-hot categorical) | 2 | 2 | Knaus et al. (1995) — [UCI ML Repository (ID 880)](https://archive.ics.uci.edu/dataset/880/support2) |
| Riboflavin (*Bacillus subtilis*, 71 strains) | 4 088 genes | 1 | 1 | Bühlmann et al. (2014) — R package `hdi` (`data(riboflavin)`; [CRAN archive](https://cran.r-project.org/src/contrib/Archive/hdi/), [CRAN page](https://cran.r-project.org/package=hdi)) |

\* `d` denotes the number of prepared predictor columns per task before dropping columns that are constant within an
individual subsample.

### OpenML data IDs and task breakdown

**Classification (34 tasks, 12 cohorts):**
- **METABRIC (22 tasks, 1 cohort):** ER, PR, grade, luminal B vs A, lobular vs ductal, claudin-low, lymph-node status,
  death from breast cancer; somatic mutations in TP53, PIK3CA, GATA3, MAP3K1, CDH1 and KMT2C; HER2+, IntClust 10,
  stage 2–4 vs 1, cellularity, menopausal status, IntClust 3, IntClust 8, chemotherapy.
- **Gut microbiome (2 cohorts):** age above cohort median (`cdi_schubert`, `hiv_noguerajulian`).
- **SUPPORT2 (2 tasks, 1 cohort):** in-hospital death; death by end of follow-up.
- **Riboflavin (1 cohort):** riboflavin production rate above median.
- **OpenML (7 cohorts):**
  - Spambase: [`44`](https://www.openml.org/d/44)
  - German credit: [`46421`](https://www.openml.org/d/46421)
  - Phishing: [`46868`](https://www.openml.org/d/46868)
  - Taiwanese bankruptcy: [`46962`](https://www.openml.org/d/46962)
  - Polish bankruptcy: [`46950`](https://www.openml.org/d/46950)
  - COIL 2000 caravan insurance: [`46916`](https://www.openml.org/d/46916)
  - SYLVA (`sylva_prior`): [`1040`](https://www.openml.org/d/1040)

**Regression (8 tasks, 7 cohorts):**
- **SUPPORT2 (2 tasks, 1 cohort):** length of stay (`slos`); hospital charges (`charges`).
- **Riboflavin (1 cohort):** log riboflavin production rate.
- **OpenML-CTR23 (5 cohorts):**
  - Diamonds (`price`): [`44979`](https://www.openml.org/d/44979)
  - FPS benchmark (`frames per second`): [`44992`](https://www.openml.org/d/44992)
  - King County house sales (`sale price`): [`44989`](https://www.openml.org/d/44989)
  - Social mobility (`number of sons`): [`44987`](https://www.openml.org/d/44987)
  - Video transcoding (`transcoding time`): [`44974`](https://www.openml.org/d/44974)

In the paper's regression benchmark, non-negative right-skewed targets (`min(y) >= 0` and sample `skew(y) > 1`) were
transformed via `log(1 + y)` prior to subsampling; `KAFS.fit` itself leaves `y` untransformed.

## License and citation

MIT License (see `LICENSE`). Citation details will be added upon publication.
