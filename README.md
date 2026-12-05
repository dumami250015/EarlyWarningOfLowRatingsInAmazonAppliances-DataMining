# Early Warning of Low Ratings in Amazon Appliances

**IT160IU – Data Mining · Fall 2026**

This project scores an Amazon Appliances parent product after its first **10 valid reviews**. The prediction is whether **at least two of reviews 11–15 will give it one or two stars**. Products are ranked by risk so a reviewer can decide which cases to inspect under a limited review budget.

The recommended Logistic text model achieved **0.5323 mean Average Precision (AP)** across 30 paired test folds. At a **5% review budget**, its alerts achieved **75.0% precision** and found **20.1% of RISK products** on the ten original test folds.

[Research report](report.pdf) · [Quick start](#quick-start) · [Results](#results) · [Technical instructions](code/README.md)

## Current study

The final report uses the [matched-feature study and follow-up](code/README.md#follow-up-study). It compares Logistic and CatBoost on identical numeric and text inputs across 30 paired test folds and evaluates the deployed Logistic text design under calendar drift and review-capacity constraints. PrefixSpan is available for exploratory sequence analysis. The deployment bundle uses the observed review and numeric context features.

| Matched input | Logistic AP | CatBoost AP |
| --- | ---: | ---: |
| Six base features | 0.5117 | 0.5078 |
| Numeric history and review context | 0.5145 | 0.5134 |
| Context and review text | 0.5323 | 0.5295 |

The nominal 95% interval with dependence correction for CatBoost minus Logistic on shared text inputs is **[−0.0080, +0.0024]**. Text adds **0.0178 AP** to Logistic context across the 30 matched splits. Across the five overlapping Logistic forward holdouts, text plus context changed AP by **−0.0070 to +0.0076** relative to base. All five intervals include zero. The disjoint 2020–2021 window produced a **+0.0122 AP** gain, with a nominal interval of **[+0.0032, +0.0211]**. [Paired contrasts](code/runs/study_v3/contrasts.csv) · [Capacity uncertainty](code/runs/study_v3/operation.json) · [Forward holdouts](code/runs/study_v3_transfer/intervals.csv)

The follow-up tested a review-rating text learner on the pinned corpus, complaint vocabularies, shorter feature stacks, and frozen MiniLM embeddings. The pruned four-view stack took **10.3 s per fold** against **36.4 s** for the full stack during the matched study. Its point AP difference was **−0.0005**, with an interval whose lower bound fell below the tolerated −0.001 AP margin. The full Logistic text bundle remains the deployed model. [Ablations and timings](code/runs/study_v3/variant_metrics.csv)

From `code/` with the project environment installed, score a product with the saved model or regenerate the final report:

```powershell
& .\.venv\Scripts\python.exe study_model.py predict --policy cost
& .\.venv\Scripts\python.exe study_weka.py --bundle runs\study_v3_weka --model logistic --predict data\demo_history.json
& .\.venv\Scripts\python.exe study_v3_report.py --output report_reproduced.pdf
```

The [saved text bundle](code/models_text/) contains `CATBOOST_TEXT.cbm`, `LOGISTIC_TEXT.joblib`, the fitted text stack and metadata. The [Weka study](code/runs/study_v3_weka/) includes the `DECISIONTREE.model` and `WEKA_LOGISTIC.model` Step 2 exports. The [follow-up results](code/runs/study_v3/) archive held-out comparisons, operational uncertainty and feature explanations. The remainder of this README documents the archived benchmark and its original commands for comparison.

## Table of contents

- [Current study](#current-study)
- [Prediction task and dataset](#prediction-task-and-dataset)
  - [How one training example is formed](#how-one-training-example-is-formed)
  - [Cleaning and prepared data](#cleaning-and-prepared-data)
- [Pipeline and evaluation design](#pipeline-and-evaluation-design)
  - [What the revised model sees](#what-the-revised-model-sees)
  - [How the comparisons are run](#how-the-comparisons-are-run)
- [Results](#results)
  - [Ranking performance](#ranking-performance)
  - [Alert policies and review budgets](#alert-policies-and-review-budgets)
  - [Time-based validation and limitations](#time-based-validation-and-limitations)
- [Quick start](#quick-start)
  - [Set up the environment](#set-up-the-environment)
  - [Score one product with the revised model](#score-one-product-with-the-revised-model)
  - [Use a saved baseline or run one fold](#use-a-saved-baseline-or-run-one-fold)
- [Reproduce the experiments](#reproduce-the-experiments)
  - [Prepare the revision workspace](#prepare-the-revision-workspace)
  - [Run the comparisons and build a model](#run-the-comparisons-and-build-a-model)
  - [Evaluate an explicit train and test split](#evaluate-an-explicit-train-and-test-split)
  - [Regenerate the report and verify the package](#regenerate-the-report-and-verify-the-package)
- [Repository guide](#repository-guide)
- [Authors](#authors)

## Prediction task and dataset

### How one training example is formed

A `parent_asin` identifies a parent product and may group multiple variants. Each eligible parent contributes one example. Sort its valid reviews chronologically, then form the following two windows.

| Window | What it supplies |
| --- | --- |
| **Reviews 1–10** | The observed history. The model uses the scores, timestamps and supported review fields available at the decision point after review 10. |
| **Reviews 11–15** | The supervised outcome. Count how many of these five ratings are 1 or 2 stars. The label is `RISK` if the count is at least two and `NORMAL` otherwise. |

For example, an observed history of `[5, 5, 4, 5, 3, 5, 4, 2, 5, 1]` gives a mean of `3.9` and a low-rating share of `0.2`. If the next five ratings turn out to be `[4, 2, 5, 1, 4]`, there are two low ratings and the actual outcome is `RISK`. Only the first window is provided when scoring a product.

### Cleaning and prepared data

The source is the Appliances category of Amazon Reviews 2023. The download script pins a data revision and checks both the byte count and SHA-256. The raw file is **929,451,412 bytes** (about **886.39 MiB**) and is downloaded separately. [Dataset documentation](https://amazon-reviews-2023.github.io/) · [Source manifest](code/data/prepared/source_manifest.json)

1. Stream the JSONL and validate the parent, variant and reviewer IDs, rating and timestamp.
2. Deduplicate scans of the same event using the combination of parent ID, timestamp, variant ID, reviewer ID and rating.
3. Group by parent and preserve chronological order. Exclude products with fewer than 15 valid reviews and histories with ambiguous ordering in the first 15 reviews or at the review 15/16 boundary.
4. Reconcile the revised extraction against the locked product cohort before adding context and text. Store alternate outcomes separately from model inputs.

| Data checkpoint | Count |
| --- | ---: |
| Raw review rows | 2,128,605 |
| Duplicate events removed | 22,657 |
| Valid reviews after deduplication | 2,105,948 |
| Parent products with valid reviews | 94,319 |
| Parents excluded for fewer than 15 valid reviews | 76,439 |
| Parents excluded for ambiguous order | 12 |
| **Eligible parent products** | **17,868** |
| `NORMAL` | 14,502 (81.16%) |
| `RISK` | 3,366 (18.84%) |

The [prepared product table](code/data/prepared/products.csv.gz) has five columns. `history_ratings` and `history_timestamps_ms` are JSON arrays with ten aligned values. `parent_asin` identifies the product and its fold. `future_low_count` and `label` record the supervised outcome. [Data profile](code/data/prepared/data_profile.json) · [Review 10 and 15 timestamps](code/data/prepared/product_dates.csv)

![Review distributions, timing and eligible-product risk by year](code/runs/revision_diagnostics/eda.png)

## Pipeline and evaluation design

### What the revised model sees

| Feature group | Information available after review 10 |
| --- | --- |
| **Base** | Mean stars, shares of low (1–2), middle (3) and high (4–5) ratings, last rating, and elapsed days from the first to the tenth review. |
| **History** | Adds dispersion, number of one-star reviews, recent averages and low-rating counts, rating trend, time since the last low rating in review positions, longest low-rating streak, and summaries of review gaps. |
| **Context** | Adds variant concentration, number of distinct reviewers, verified purchase shares and review text length summaries. Variant and reviewer IDs are used to compute aggregates. They are excluded as direct predictors. |
| **Text** | Joins observed titles and review bodies. A stateless hash maps unigrams and bigrams to 65,536 columns. TF-IDF weights and logistic coefficients are learned on training subsets. The resulting out-of-fold score becomes one feature for CatBoost. |
| **Constrained sequences** | Searches for contiguous patterns of length two or three within the last five observed reviews. A token combines the exact rating and an incoming short (≤7 days) or long gap. Training patterns with at least 1% support are ranked by mutual information, retaining up to 12. The model receives match counts and the last matched position. |

The comparison builds from base to history to context, then tests text and constrained sequences separately on top of context. The **full** model combines both additions.

For example, `1L 1S` means two consecutive one-star reviews in the final five observed reviews, with a long gap before the first and a short gap before the second. In the fold-1 training vocabulary, this pattern has about **1.6% support**, a **66.9% RISK rate** and **3.55× lift**. Support measures how often a pattern appears. Lift compares the risk rate among products with the pattern to the training prevalence. A pattern can have high lift and still add little ranking signal if other features already describe similar histories. [Fold-wise pattern statistics](code/runs/revision_cv/patterns.csv)

The original PrefixSpan comparison remains available. It uses low/middle/high symbols, length-two and length-three subsequences with gaps, 5% minimum support, and presence flags. The revised method’s contiguous, time-aware representation is evaluated separately. Both mine patterns on training products.

Helpful-vote totals lack a reliable as-of timestamp. Realized lifetime review counts and average scores summarize future information, and the available catalog metadata is an unversioned snapshot. These fields are excluded so the prediction can be interpreted at review 10. Historical text and verified flags are assumed to reflect what was observable with each review. [Revision feature code](code/revision_features.py) · [Original PrefixSpan code](code/prefixspan.py)

### How the comparisons are run

- **Original reference.** The archived 10-fold split uses stratified parent-product folds with seed 42. J48, CatBoost, XGBoost and the two PrefixSpan variants share the folds. The expanded Weka screen runs eight configurations on the same ARFF folds. Simple scores, Beta–Binomial and Python logistic regression provide additional reference points. [Original split](code/runs/experiment_01/folds.csv) · [Weka results](code/runs/revision_weka/summary.csv)
- **Revised feature comparison.** The six fixed CatBoost configurations reuse the original 10 folds, then repeat on two new stratified partitions with seeds 43 and 44. Within a run, configuration pairs see the same test products. Reported repeat-based differences use corrected 95% intervals and Holm-adjusted p-values. The tuning experiment is reported separately on the original outer folds. [Run metadata](code/runs/revision_cv/run_info.json) · [Inner search](code/runs/revision_cv/inner_search.csv)
- **Training boundaries.** Sequence selection uses only the current training partition. For text stacking, each training row receives a text score from a model that did not fit that row. The text model refitted on the current training partition scores the held-out rows. Calibration and operating thresholds use inner out-of-fold predictions, leaving the outer test fold for evaluation.
- **Supplementary experiments.** The archive includes alternative outcome definitions, three forward calendar splits, and the earlier MLP and Conv1D comparison on matched review-history inputs. Conv1D reached **0.5136 AP** in that separate comparison. The revised inference bundle uses CatBoost. [Alternative outcomes](code/runs/revision_cv/alternate_outcomes.csv) · [Neural comparison](code/runs/neural_comparison/summary.csv)

## Results

### Ranking performance

**Average Precision (AP)** summarizes how well the scores rank `RISK` products above `NORMAL` products. The constant-score reference is about **0.1884**, the prevalence of `RISK`. By comparison, an always-`NORMAL` classifier achieves **81.16% accuracy** with zero `RISK` recall.

The values below are mean AP on the original ten outer folds. The revised **fixed** configurations use shared settings to isolate the effects of inputs. The tuned row uses a separate inner model-selection procedure.

| Model or feature set | Mean AP |
| --- | ---: |
| Weka J48 | 0.3818 |
| Weka Logistic (strongest in the Weka screen) | 0.5114 |
| CatBoost base | 0.5070 |
| CatBoost + history | 0.5069 |
| CatBoost + history and context | 0.5128 |
| CatBoost + context and constrained sequences | 0.5133 |
| CatBoost + context and text | 0.5269 |
| CatBoost full (context, text and constrained sequences) | 0.5267 |
| CatBoost full, separate nested tuning | 0.5294 |

[Weka screen](code/runs/revision_weka/summary.csv) · [Revision summary](code/runs/revision_cv/summary.csv) · [Original five configurations](code/runs/experiment_01/summary.csv)

| Paired comparison across 30 splits | Mean change in AP | Corrected 95% CI |
| --- | ---: | ---: |
| Context vs. history | +0.0064 | [+0.0019, +0.0108] |
| Context + text vs. context | +0.0137 | [+0.0092, +0.0182] |
| Context + sequences vs. context | −0.00002 | [−0.0030, +0.0030] |
| Full vs. context + text | +0.0003 | [−0.0025, +0.0031] |
| Full vs. base | +0.0196 | [+0.0118, +0.0274] |

Weka Logistic’s result puts the gap between CatBoost and J48 in context. Likewise, the small positive differences for the original PrefixSpan variants remain uncertain across repeats. The corrected intervals concern the paired changes in this dataset and do not establish equivalence when they include zero. [Revised contrasts](code/runs/revision_cv/paired_intervals.csv) · [Original PrefixSpan contrasts](code/runs/revision_legacy/paired_intervals.csv)

### Alert policies and review budgets

AP describes ranking. A threshold determines how many scores become alerts. The following fold means use the same fixed full model. For the learned policies, sigmoid calibration and thresholds are estimated from training predictions within each fold. The cost policy treats a missed risk as three times as costly as a false alert.

| Policy | Mean threshold | Products flagged | RISK precision | RISK recall | RISK F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw score at 0.5 | 0.5000 | 7.75% | 66.41% | 27.36% | 0.3874 |
| Calibrated score at 0.5 | 0.5000 | 7.11% | 68.00% | 25.67% | 0.3725 |
| Calibrated score, F2 policy | 0.1243 | 49.37% | 30.50% | 79.83% | 0.4412 |
| Calibrated score, cost policy | 0.2480 | 22.64% | 45.98% | 55.08% | 0.5004 |

F2 weights recall more than precision. The cost policy flags fewer products in this evaluation and reduces the specified cost per product from **0.4365** at the raw 0.5 threshold to **0.3765**. If reviewers can inspect only the top **5%** of products, the fixed full model’s mean **precision is 75.00%** and its **recall is 20.05%**. The fold thresholds above are descriptive means. The final inference bundle stores thresholds fitted for the saved model. [Fold metrics](code/runs/revision_cv/metrics.csv) · [Saved thresholds](code/models_revised/metadata.json)

![Precision–recall, reliability and cumulative gain for the held-out predictions](code/runs/revision_diagnostics/evaluation.png)

### Time-based validation and limitations

The calendar runs train on products whose 15th review occurred before the cutoff and test on products whose 10th review occurred on or after it. Products spanning that boundary are excluded.

| Cutoff (UTC) | Test products | RISK prevalence | Base AP | Full AP |
| --- | ---: | ---: | ---: | ---: |
| 2019-01-01 | 10,160 | 21.79% | 0.5075 | 0.5181 |
| 2020-01-01 | 7,565 | 23.53% | 0.5318 | 0.5400 |
| 2021-01-01 | 4,861 | 23.68% | 0.5516 | 0.5593 |

The paired bootstrap interval is positive at the 2019 cutoff and includes zero at the two later cutoffs. Test prevalence varies, so the archive also reports normalized AP, AP lift, Brier score and log loss. [Calendar scores](code/runs/revision_calendar/calendar_metrics.csv) · [Split counts and intervals](code/runs/revision_calendar/calendar_splits.csv)

- Performance was measured in a single category and only for products with fully observed outcomes. **5,474** other products had 10–14 valid reviews. Their scores were analyzed without using them to estimate accuracy. [Cohort comparison](code/runs/revision_diagnostics/unlabeled_shift.csv)
- The label measures future **ratings**, which may reflect many causes. The median time from review 10 to review 15 was about **115 days**, and the 90th percentile was about **456 days**. The prediction horizon therefore varies in calendar time. [Outcome delays](code/runs/revision_diagnostics/outcome_delay_quartiles.csv)
- Product-level folds can mix calendar periods. The forward holdouts provide a separate check on temporal validity. Their cohorts can overlap, so the three cutoffs are descriptive rather than independent replications.

## Quick start

The saved model and the original one-fold check use files included with the project. The raw download is needed to rebuild the revised training features.

### Set up the environment

Use **Python 3.11 64-bit** and a **64-bit JDK** for the Weka commands. The revised package was verified on Windows with Python **3.11.0**, Java **17.0.4.1** and Weka **3.9.7**. Set `JAVA_HOME` to your JDK installation when the runtime cannot locate it.

Open PowerShell in the project directory, or the extracted submission directory containing `report.pdf` and `code/`. All command examples below run from `code`.

```powershell
Set-Location .\code
py -3.11 -m venv .venv
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python smoke_weka.py
& $python -m unittest discover -s tests -v
```

On macOS or Linux, the corresponding launch pattern is `python3.11 -m venv .venv`, then `.venv/bin/python`. Invoke `.venv/bin/python main.py` in place of `run.cmd`. The verified clean-package run used Windows, and the optional [neural requirements file](code/requirements-neural.txt) points to a Windows x64 CPU wheel.

### Score one product with the revised model

```powershell
& $python revision_model.py predict --bundle models_revised --input data\revision_demo.json --policy f2
```

The input is a [JSON array of exactly ten reviews](code/data/revision_demo.json) for one parent product, sorted by strictly increasing timestamp. Every review needs `parent_asin`, `asin`, `user_id`, a numeric star `rating` and a Unix `timestamp` in milliseconds. `title`, `text` and `verified_purchase` are optional. The command emits one JSON result.

```json
{
  "parent_asin": "DEMO-A",
  "model": "cat_full",
  "raw_score": 0.2777,
  "p_risk": 0.2735,
  "policy": "f2",
  "threshold": 0.1237,
  "predicted_label": "RISK"
}
```

The demo values are rounded here. `raw_score` is the CatBoost output and `p_risk` is the calibrated score. The label is `RISK` when `p_risk` meets or exceeds the selected threshold. Available policies are `half`, `f2` and `cost`, with `f2` as the default. This bundle is the refitted **fixed full model**. The nested-tuning result is an evaluation artifact.

Keep [`models_revised/`](code/models_revised/) together, including `CATBOOST_TEXT_SEQUENCE.cbm`, `REVIEW_TFIDF_LOGISTIC.joblib` and `metadata.json`. The loader verifies the artifact checksums. Load joblib artifacts from a trusted project build. [Clean-package prediction](code/runs/revision_package_verification.json)

### Use a saved baseline or run one fold

The original launcher accepts the simpler [history-only JSON](code/data/demo_history.json) for `predict` and uses the [`models/`](code/models/) directory. Its supported IDs are `j48`, `catboost`, `catboost_prefixspan`, `xgboost` and `xgboost_prefixspan`.

```powershell
.\run.cmd predict --model catboost_prefixspan --model-dir models --input data\demo_history.json
.\run.cmd evaluate --products data\prepared\products.csv.gz --config config.appliances.json --folds-file runs\experiment_01\folds.csv --fold 1 --out runs\quickcheck
```

The one-fold check fits the original five configurations on **16,081** products and scores the same **1,787** products for each. Inspect `runs\quickcheck\summary.csv` and `runs\quickcheck\predictions.csv`. Use a fresh `--out` path for each run, such as `runs\quickcheck_02` on a second attempt.

## Reproduce the experiments

### Prepare the revision workspace

```powershell
& $python fetch_data.py
& $python revision_data.py --out data\revision_workspace
```

The first command downloads the pinned JSONL or verifies the copy already on disk. The second re-extracts the additional training signals from the raw data and checks their alignment with the archived [prepared product table](code/data/prepared/products.csv.gz). It produces the history and context table, temporary review-text data, diagnostic outcomes and unlabeled cohort records. This workspace is ignored by Git and excluded from the submission archive.

If `data\revision_workspace` already exists, it can be reused. To rebuild it separately, choose a fresh directory and pass that path with `--workspace` to the revision experiment, diagnostics and training commands.

### Run the comparisons and build a model

```powershell
& $python revision_weka.py --out runs\revision_weka_rebuilt
& $python revision_weka.py --export-best runs\revision_weka_rebuilt --out models_weka_rebuilt
& $python revision_legacy_repeat.py --out runs\revision_legacy_rebuilt
& $python revision_experiment.py --repeats 3 --out runs\revision_cv_rebuilt
& $python revision_diagnostics.py calendar --out runs\revision_calendar_rebuilt
& $python revision_diagnostics.py diagnostics --run runs\revision_cv_rebuilt --out runs\revision_diagnostics_rebuilt
& $python revision_model.py train --run runs\revision_cv_rebuilt --out models_revised_rebuilt
```

- The Weka screen and the original sequence repeats can run with the archived data alone. The Weka export is selected descriptively from the screen. The archived result is [`WEKA_LOGISTIC.model`](code/models_weka/WEKA_LOGISTIC.model), separate from the five `run.cmd` inference IDs.
- For a quicker check after building the workspace, run `revision_experiment.py` with `--fold 1 --repeats 1 --out runs/revision_smoke`. Use a complete evaluation for diagnostics and refitting the revised bundle.
- For a smaller integration check after building the workspace, run `revision_experiment.py --fold 1 --repeats 1 --out runs/revision_smoke`. Full diagnostics and refitting use a complete run, which includes one held-out prediction per product for each first-repeat model.
- The final training command needs the extracted workspace and the complete run’s out-of-fold scores to fit the saved model, calibration and policy thresholds. Pass `--bundle models_revised_rebuilt` to the prediction command to use the new artifacts.
- The original five-model training, raw-to-prepared rebuild, original nested search and optional PyTorch experiment are documented in the [technical README](code/README.md).

### Evaluate an explicit train and test split

The existing CLI supports two independent files in CSV/CSV.GZ product format or in ARFF format. Products mode can fit the original five configurations. ARFF mode fits J48 and expects matching headers with the six numeric base attributes in the implementation order and nominal class `{NORMAL,RISK}` as the final attribute. See [the example ARFF](code/runs/experiment_01/fold_01/train_base.arff) for the exact schema.

```powershell
$fold = (Resolve-Path .\runs\experiment_01\fold_01).Path
.\run.cmd evaluate-split --train (Join-Path $fold 'train_products.csv.gz') --test (Join-Path $fold 'test_products.csv.gz') --config config.appliances.json --out runs\external_products
.\run.cmd evaluate-split --input-format arff --train (Join-Path $fold 'train_base.arff') --test (Join-Path $fold 'test_base.arff') --out runs\external_weka
```

Use disjoint products in your train and test files. Relative paths are resolved from the caller’s working directory, and each `--out` target must be new.

### Regenerate the report and verify the package

From `code`, run the following to recreate the current report from the archived results.

```powershell
& $python revision_report.py --output report_reproduced.pdf
```

The report builder reads the archived run names under `code/runs`. The `*_rebuilt` runs above can be compared independently without replacing those inputs. Regenerating the PDF uses the saved data profile, metrics and plots and requires no new training or PyTorch installation.

The lightweight submission bundles the report, source, prepared products, fold artifacts and saved models. The [clean-package verification log](code/runs/revision_package_verification.json) records **11 passing unit tests**, JVM startup, model reloads, and matching outputs for **1,787 ARFF** and **8,935 product-format** predictions using relative and absolute paths. The raw JSONL, intermediate text, virtual environment and downloaded installers stay local.

If pip cannot extract a dependency from a deeply nested path on Windows, use a shorter checkout or environment path. If Weka cannot find Java, check `JAVA_HOME` and rerun `smoke_weka.py` in the same shell.

## Repository guide

| Location | What to look for |
| --- | --- |
| [`report.pdf`](report.pdf) | Final report with methodology, results, diagnostics and appendices. |
| [`proposal/`](proposal/) | Assignment, original proposal, revised Vietnamese pipeline and review audit. |
| [`code/main.py`](code/main.py), [`code/run.cmd`](code/run.cmd) | Original `prepare`, `evaluate`, `evaluate-split`, `train` and `predict` commands. |
| [`code/revision_data.py`](code/revision_data.py), [`code/revision_features.py`](code/revision_features.py) | Revised extraction, constrained pattern features and fold-local text stacking. |
| [`code/revision_experiment.py`](code/revision_experiment.py), [`code/revision_diagnostics.py`](code/revision_diagnostics.py) | Repeated evaluation, threshold selection, calendar tests and diagnostics. |
| [`code/runs/revision_cv/`](code/runs/revision_cv/), [`code/runs/revision_diagnostics/`](code/runs/revision_diagnostics/) | Predictions, metrics, paired intervals, tuning, pattern records, plots and error analyses. |
| [`code/runs/revision_legacy/`](code/runs/revision_legacy/), [`code/runs/experiment_01/`](code/runs/experiment_01/) | Original sequence sensitivity results and the archived 10-fold benchmark. |
| [`code/models_revised/`](code/models_revised/), [`code/models/`](code/models/), [`code/models_weka/`](code/models_weka/) | Revised CatBoost bundle, original inference bundles and Weka Logistic export. |
| [`code/tests/`](code/tests/), [`code/README.md`](code/README.md) | Automated checks and additional technical commands. |

## Authors

| Name | Student ID |
| --- | --- |
| Võ Trí Khôi | ITCSIU24045 |
| Trương Minh Trí | ITCSIU24090 |
| Đồng Đức Dũng | ITCSIU24023 |
