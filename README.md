# Early Warning of Low Ratings in Amazon Appliances

Final project for **IT160IU – Data Mining**, Fall 2026.

Given the first **10 valid reviews** of an Amazon Appliances parent product, the project estimates whether **at least 2 of its next 5 reviews will give it 1 or 2 stars**. It compares a Weka J48 decision tree with CatBoost and XGBoost, then measures what changes when the boosting models receive sequential patterns mined from the same review history.

In the primary experiment, CatBoost achieved **0.5070 Average Precision (AP)** versus **0.3818** for J48 on the same 17,868 products and 10 test folds. CatBoost + PrefixSpan reached **0.5074**, the highest mean AP in the fixed-configuration comparison. The gain from adding sequence features was small relative to the variation across folds.

[Read the report](report.pdf)

## Table of contents

- [Prediction task](#prediction-task)
  - [Worked example](#worked-example)
- [Dataset and preprocessing](#dataset-and-preprocessing)
  - [Prepared product schema](#prepared-product-schema)
- [Methodology](#methodology)
  - [Six base features](#six-base-features)
  - [Sequence features with PrefixSpan](#sequence-features-with-prefixspan)
  - [Model comparisons](#model-comparisons)
  - [Evaluation and metrics](#evaluation-and-metrics)
- [Experimental results](#experimental-results)
  - [Primary experiment with fixed settings](#primary-experiment-with-fixed-settings)
  - [Additional experiments](#additional-experiments)
  - [Scope and limitations](#scope-and-limitations)
- [Quick start on Windows](#quick-start-on-windows)
  - [1. Create the Python environment](#1-create-the-python-environment)
  - [2. Predict with a saved model](#2-predict-with-a-saved-model)
  - [3. Evaluate a single real fold](#3-evaluate-a-single-real-fold)
- [Reproduce the experiments](#reproduce-the-experiments)
  - [Run all ten folds and train final models](#run-all-ten-folds-and-train-final-models)
  - [Rebuild the product dataset from raw reviews](#rebuild-the-product-dataset-from-raw-reviews)
  - [Evaluate your own train and test files](#evaluate-your-own-train-and-test-files)
  - [Run the additional experiments](#run-the-additional-experiments)
  - [Run tests and regenerate the PDF](#run-tests-and-regenerate-the-pdf)
  - [Troubleshooting](#troubleshooting)
- [Repository layout and experiment artifacts](#repository-layout-and-experiment-artifacts)
- [Team](#team)

## Prediction task

The unit of analysis is a **parent product**, identified by `parent_asin`. Multiple product variants can belong to the same parent. Each eligible parent contributes one labeled sample.

| Reviews | Role |
| --- | --- |
| **1–10** | Observed history. These ratings and timestamps are available when the model produces its score, immediately after the tenth valid review. |
| **11–15** | Outcome window. A product receives label `RISK` if two or more of these reviews give it 1–2 stars. Otherwise, it receives label `NORMAL`. |

### Worked example

| Step | Example |
| --- | --- |
| History available to the model | `[5, 5, 4, 5, 3, 5, 4, 2, 5, 1]` |
| Features computed from the history | Mean rating `3.9`, low-rating share `0.2`, three-star share `0.1`, high-rating share `0.7`, last rating `1`, and a review span calculated from the timestamps. |
| Outcome observed later | `[4, 2, 5, 1, 4]` contains two low ratings, so the true label is `RISK`. These five ratings are used only to establish the label during dataset preparation. |

For live inference, a product needs the ten historical reviews. For supervised training or evaluation, the five later reviews must also be available so the actual outcome can be determined.

## Dataset and preprocessing

The source is the **Appliances** category of **Amazon Reviews 2023**, published by the McAuley Lab. The download script pins a specific dataset revision and verifies both the byte count and SHA-256 checksum. The raw file is **929,451,412 bytes** (about **886.39 MiB**) and is downloaded separately when rebuilding the prepared dataset. [Dataset paper](https://arxiv.org/abs/2403.03952) · [Source manifest](code/data/prepared/source_manifest.json)

1. **Validate reviews.** Stream the JSONL source and validate product IDs, reviewer ID, star rating and millisecond timestamp. Review text, images, helpful votes and verified-purchase status are excluded from the feature set.
2. **Remove duplicate events.** SQLite deduplicates rows with the same combination of parent product ID, timestamp, variant ID, reviewer ID and rating.
3. **Order reviews by parent product.** Sort valid reviews chronologically within each parent. Exclude products with fewer than 15 reviews, timestamp ties within the first 15 reviews, or an equal timestamp between reviews 15 and 16 that makes the outcome-window boundary ambiguous.
4. **Export a labeled product table.** Store the first ten ratings and timestamps, the low-rating count in the next five reviews, and the label. Store the timestamps of reviews 10 and 15 in a separate file for the calendar-based experiment.

| Processing stage | Count |
| --- | ---: |
| Raw review rows | 2,128,605 |
| Duplicate review rows removed | 22,657 |
| Valid, deduplicated reviews | 2,105,948 |
| Parent products with valid reviews | 94,319 |
| Parent products excluded for insufficient reviews | 76,439 |
| Parent products excluded for ambiguous review order | 12 |
| **Eligible parent products** | **17,868** |
| `NORMAL` products | 14,502 (81.16%) |
| `RISK` products | 3,366 (18.84%) |

The repository includes [the prepared product table](code/data/prepared/products.csv.gz), [the preprocessing audit](code/data/prepared/data_profile.json), and [the review dates used for calendar splitting](code/data/prepared/product_dates.csv). The prepared table is the input to evaluation and training, so the raw download is optional for those workflows.

![Distribution of NORMAL and RISK labels among eligible products](code/data/prepared/label_distribution.png)

### Prepared product schema

| Column | Meaning |
| --- | --- |
| `parent_asin` | Unique, nonblank parent-product ID. |
| `history_ratings` | JSON array of the ten historical ratings in chronological order. |
| `history_timestamps_ms` | JSON array of ten strictly increasing Unix timestamps in milliseconds, aligned with the ratings. |
| `future_low_count` | Number of 1–2-star ratings in reviews 11–15, from 0 to 5. |
| `label` | `NORMAL` or `RISK`, derived from `future_low_count`. |

The evaluation CLI accepts the same schema from either `.csv` or `.csv.gz` files. During model fitting, the two history columns supply the features, the label supplies the target, and the product ID identifies the row and its fold. [Product file validation](code/data_io.py)

## Methodology

### Six base features

| Feature | Calculation from reviews 1–10 |
| --- | --- |
| `mean_rating` | Sum the ten ratings and divide by ten. |
| `low_ratio` | Count 1–2-star ratings and divide by ten. |
| `neutral_ratio` | Count 3-star ratings and divide by ten. |
| `high_ratio` | Count 4–5-star ratings and divide by ten. |
| `last_rating` | Take the rating at position 10. |
| `span_days` | Subtract the first timestamp from the tenth and convert milliseconds to days. |

The rating shares describe the composition of the history, while `last_rating` captures the most recent rating and `span_days` describes how quickly the first ten reviews accumulated. [Feature implementation](code/features.py)

### Sequence features with PrefixSpan

1. **Encode the history.** Convert 1–2 stars to `L`, 3 stars to `M`, and 4–5 stars to `H`. The worked example becomes `H H H H M H H L H L`.
2. **Mine frequent ordered subsequences.** Extend each candidate prefix through the suffixes of sequences that contain it. Keep patterns of length two or three that appear in at least **5% of training products**. Each product contributes at most one count to a pattern's support, even if it contains multiple matches.
3. **Turn patterns into binary features.** A pattern column is `1` if its symbols occur in order in the history and `0` otherwise. Gaps are allowed. For example, `H–L–L` matches positions 7, 8 and 10 of the worked example.
4. **Reuse the training vocabulary for evaluation.** Each outer fold mines its vocabulary on the training products. That same vocabulary and column order are used for the held-out products. The primary run retained 32 patterns per fold. The inference artifacts include a separate vocabulary fitted during final training on the full prepared dataset. [PrefixSpan implementation](code/prefixspan.py) · [Example fold vocabulary](code/runs/experiment_01/fold_01/patterns.json)

### Model comparisons

| Configuration | CLI ID | Inputs |
| --- | --- | --- |
| Weka J48 | `j48` | Six base features. |
| CatBoost | `catboost` | Six base features. |
| CatBoost + PrefixSpan | `catboost_prefixspan` | Base features plus binary sequence features. |
| XGBoost | `xgboost` | Six base features. |
| XGBoost + PrefixSpan | `xgboost_prefixspan` | Base features plus binary sequence features. |

The J48 baseline runs through Weka in a JVM. Python handles the data pipeline, automation and metric calculation. For the primary comparison, both boosting families use CPU training with **300 iterations or trees**, **maximum depth 4** and **learning rate 0.05**. Within each family, the fixed settings are shared between the base and sequence versions so their paired differences measure the effect of adding the sequence columns under those settings. [Experiment configuration](code/config.appliances.json)

### Evaluation and metrics

The primary run uses **stratified 10-fold cross-validation** at the parent-product level with seed **42**. The stored fold file gives every configuration the same test products. Every eligible product receives one held-out prediction per configuration, yielding **89,340 predictions** across five configurations. [Fold assignments](code/runs/experiment_01/folds.csv) · [Prediction audit](code/runs/verification.json)

| Metric | What it tells you |
| --- | --- |
| Average Precision (AP) | How well the scores rank `RISK` products ahead of `NORMAL` products across thresholds. It is the primary metric because `RISK` is the minority class. |
| Accuracy | Fraction of all products classified correctly at the fixed threshold. |
| Macro-F1 | Mean of the two class-specific F1 scores, giving each class equal weight. |
| `RISK` precision | Fraction of emitted risk alerts that are truly `RISK`. |
| `RISK` recall | Fraction of actual `RISK` products that trigger a risk alert. |

All threshold-based metrics use `p_risk >= 0.5` to emit a `RISK` label. An all-`NORMAL` classifier would already achieve **81.16% accuracy** and **0% `RISK` recall**. For AP, a tied-score ranking has a reference value near the `RISK` prevalence of **0.1884**.

## Experimental results

### Primary experiment with fixed settings

AP is the mean ± standard deviation of the 10 fold-level AP scores. The other metrics are fold means.

| Model | `RISK` AP ↑ | Accuracy | Macro-F1 | `RISK` precision | `RISK` recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weka J48 | 0.3818 ± 0.0351 | 83.40% | 0.6213 | 68.28% | 22.49% |
| CatBoost | 0.5070 ± 0.0323 | 83.47% | 0.6261 | 67.81% | 23.32% |
| CatBoost + PrefixSpan | **0.5074 ± 0.0321** | 83.61% | 0.6303 | 68.60% | 23.92% |
| XGBoost | 0.5041 ± 0.0325 | 83.36% | 0.6252 | 66.61% | 23.38% |
| XGBoost + PrefixSpan | 0.5049 ± 0.0333 | 83.61% | **0.6321** | 68.23% | **24.30%** |

- **CatBoost outperformed J48 on the same inputs.** Using the same six features, CatBoost improved mean AP by **0.1252** and achieved higher AP on all 10 test folds.
- **Adding PrefixSpan gave small AP gains.** The mean paired gains were **0.0003** for CatBoost and **0.0008** for XGBoost, computed from unrounded scores. PrefixSpan improved AP on five of ten CatBoost folds and seven of ten XGBoost folds.
- **The alert threshold determines how many cases are caught.** At `0.5`, CatBoost + PrefixSpan produced **805 true alerts** and **367 false alerts** while missing **2,561** of the **3,366** actual `RISK` cases. For an alerting use case, select a threshold on development data according to the cost of missed cases and false alerts.

[Aggregate metrics and confusion counts](code/runs/experiment_01/summary.csv) · [Paired fold differences](code/runs/experiment_01/paired_deltas.csv)

### Additional experiments

| Experiment | Design and result |
| --- | --- |
| Nested hyperparameter search | Retains the primary outer test folds. Each boosting family evaluates nine configurations on three inner training/validation folds using the base features. The winning settings are shared between its base and PrefixSpan versions. The best tuned mean AP is **0.5095** for CatBoost. [Scores](code/runs/experiment_tuned/summary.csv) · [Selected parameters](code/runs/experiment_tuned/selected_params_by_fold.json) |
| Calendar holdout | Uses **January 1, 2021 UTC** as the cutoff. The training set contains **11,430** products that reached review 15 before it. The test set contains **4,861** products that reached review 10 on or after it. The **1,577** crossing samples are excluded. CatBoost + PrefixSpan reaches **0.5538 AP** on this test set, where `RISK` prevalence is **23.68%**. [Split counts](code/runs/calendar_2021/temporal_info.json) · [Scores](code/runs/calendar_2021/summary.csv) |
| Neural and matched-input comparison | Gives Conv1D, MLP, CatBoost and XGBoost the same historical information, including rating positions, time gaps and base features. Conv1D reaches **0.5136 mean AP**, compared with **0.5108** for CatBoost and **0.5103** for MLP in the matched-input comparison. [Scores](code/runs/neural_comparison/summary.csv) |

### Scope and limitations

- The outcome measures **future review ratings**. The experiment does not establish the causes of low ratings or verify product defects.
- Labeled evaluation requires 15 valid reviews within the dataset's observation period. Products with just 10–14 reviews can be scored, but their full outcome window is unobserved and they are excluded from the evaluation cohort.
- Product-level cross-validation can mix calendar periods across folds. The calendar holdout provides a separate time-based check, and its different class prevalence changes the AP reference level.
- The experiments use one product category. Results for other categories or collection periods require further evaluation.

## Quick start on Windows

These steps run a saved model and then check one real test fold. Both use files already included in the repository.

### 1. Create the Python environment

Use **64-bit Python 3.11** and a **64-bit JDK** for Weka J48. The primary experiment ran with Python 3.11.0, Java 25.0.4.1 and Weka 3.9.7. Git is required for the clone command. The following commands use PowerShell.

```powershell
git clone https://github.com/dumami250015/EarlyWarningOfLowRatingsInAmazonAppliances-DataMining.git
Set-Location .\EarlyWarningOfLowRatingsInAmazonAppliances-DataMining\code

py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe smoke_weka.py
```

`pip check` checks for incompatible or missing installed dependencies. The Weka smoke test checks that Python can start the JVM and fit a small J48 model. All commands below assume the current directory is `code`, unless specified otherwise. The launcher uses `code/.venv` and resolves user-supplied paths relative to the current directory.

### 2. Predict with a saved model

```powershell
.\run.cmd predict --model catboost_prefixspan --model-dir models --input data\demo_history.json
```

The [demo input](code/data/demo_history.json) contains exactly three keys. `parent_asin` identifies the product. `history_ratings` and `history_timestamps_ms` hold the ten chronological ratings and their corresponding timestamps. To score another product, supply a JSON file with the same structure and use its path with `--input`.

The demo returns JSON like the following, with the score rounded here for readability.

```json
{
  "parent_asin": "DEMO-A",
  "model": "catboost_prefixspan",
  "p_risk": 0.3015,
  "threshold": 0.5,
  "predicted_label": "NORMAL"
}
```

The model score is below the saved threshold, so the command emits `NORMAL`. To use a different saved configuration, change `--model` to one of the five IDs in the [model table](#model-comparisons). Keep the entire [model directory](code/models/) together when moving it. The loader checks the model file's checksum and uses the saved threshold, feature order and sequence vocabulary.

### 3. Evaluate a single real fold

```powershell
.\run.cmd evaluate --products data\prepared\products.csv.gz --config config.appliances.json --folds-file runs\experiment_01\folds.csv --fold 1 --out runs\quickcheck
```

This fits all five configurations with **16,081 training products** and scores the same **1,787 test products** for each. Look in `runs\quickcheck\summary.csv` for one metric row per configuration and in `runs\quickcheck\predictions.csv` for the held-out scores. For any command with `--out`, use a fresh output path. For example, use `runs\quickcheck_02` the next time.

## Reproduce the experiments

### Run all ten folds and train final models

```powershell
.\run.cmd evaluate --products data\prepared\products.csv.gz --config config.appliances.json --folds-file runs\experiment_01\folds.csv --out runs\reproduced
.\run.cmd train --products data\prepared\products.csv.gz --evaluation-run runs\reproduced --out models_rebuilt
```

The first command repeats the fixed comparison with the archived fold assignments. Compare `runs\reproduced\summary.csv` to the [primary summary](code/runs/experiment_01/summary.csv). The second command uses the completed evaluation run to configure a final fit on the **full** labeled dataset and saves the binaries and metadata to `models_rebuilt`. Use `--model-dir models_rebuilt` with `predict` to load them. The held-out evaluation scores come from the fold-specific models, before this final fit.

### Rebuild the product dataset from raw reviews

```powershell
& .\.venv\Scripts\python.exe fetch_data.py
$source = (Get-Content data\prepared\source_manifest.json -Raw | ConvertFrom-Json).source_url
.\run.cmd prepare --raw data\raw\Appliances.jsonl --config config.appliances.json --source-url $source --out data\rebuilt
```

`fetch_data.py` downloads and verifies the pinned raw file, or verifies the existing file if it is already present. The preparation command writes `products.csv.gz`, the review timestamps, cohort statistics, plots and source metadata to `data\rebuilt`. To evaluate the rebuilt dataset, use `data\rebuilt\products.csv.gz` in place of the archived input. Keep its accompanying manifest in the same directory.

### Evaluate your own train and test files

The repository includes matching train and test files for fold 1. The following commands use those files as examples. Replace the two paths to use your own split and keep the train and test product IDs disjoint.

```powershell
$fold = (Resolve-Path .\runs\experiment_01\fold_01).Path

.\run.cmd evaluate-split --train (Join-Path $fold 'train_products.csv.gz') --test (Join-Path $fold 'test_products.csv.gz') --config config.appliances.json --out runs\external_split
.\run.cmd evaluate-split --input-format arff --train (Join-Path $fold 'train_base.arff') --test (Join-Path $fold 'test_base.arff') --out runs\external_weka
```

**Products mode** accepts the prepared CSV schema and evaluates all five configurations by default. Use `--models catboost catboost_prefixspan`, for example, to run a smaller comparison. **ARFF mode** evaluates J48 using two matching headers with the six numeric base features in the documented order and the nominal class `{NORMAL,RISK}` as the final attribute. [CLI details and path examples](code/README.md)

### Run the additional experiments

```powershell
.\run.cmd evaluate --products data\prepared\products.csv.gz --config config.appliances.json --folds-file runs\experiment_01\folds.csv --tune --out runs\tune_reproduced
& .\.venv\Scripts\python.exe calendar_split.py --out runs\calendar_reproduced
& .\.venv\Scripts\python.exe -m pip install -r requirements-neural.txt
& .\.venv\Scripts\python.exe neural_extensions.py --out runs\neural_reproduced
```

The calendar script reads the prepared product file and the review 10 and 15 timestamps. The neural script reuses the saved outer folds, selects the training epoch on an inner validation subset, and saves per-fold checkpoints. Its separate requirements file installs a CPU PyTorch build for Windows x64 and Python 3.11.

### Run tests and regenerate the PDF

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe build_report.py --tuned runs\experiment_tuned --temporal runs\calendar_2021 --neural runs\neural_comparison --output report_reproduced.pdf
```

The PDF builder reads the archived data profile and metrics, so regenerating the report does not require rerunning the experiments or installing PyTorch. The report generator and saved run artifacts are part of the repository.

### Troubleshooting

| Symptom | Check |
| --- | --- |
| `py -3.11` cannot find Python | Install 64-bit Python 3.11 and verify that the Windows Python launcher can find it with `py -3.11 --version`. |
| `run.cmd` reports a missing environment | Create `code/.venv` as shown in setup. From the repository root, use `.\code\run.cmd` and paths relative to the root. |
| Weka cannot find a JVM | Set `JAVA_HOME` to the 64-bit JDK installation directory and rerun `smoke_weka.py` from the same PowerShell session. |
| A command rejects an existing output directory | Change `--out` to a new path so the existing run stays available for comparison. |
| Training rejects the evaluation run | Use a completed ten-fold run for the same prepared dataset. A single-fold check or explicit train/test split is insufficient for `--evaluation-run`. |
| The download fails size or checksum verification | Keep the archived prepared dataset available for model work. For another download attempt, use `fetch_data.py --out` with a fresh destination. |

## Repository layout and experiment artifacts

| Path | Contents |
| --- | --- |
| [`report.pdf`](report.pdf), [`proposal/`](proposal/) | Final research report, assignment, proposal, pipeline and implementation plan. |
| [`code/main.py`](code/main.py), [`code/run.cmd`](code/run.cmd) | CLI and Windows launcher for preparation, evaluation, training and prediction. |
| [`code/preparation.py`](code/preparation.py), [`code/features.py`](code/features.py), [`code/prefixspan.py`](code/prefixspan.py) | Review cleaning, sample construction, numeric features and sequence mining. |
| [`code/models.py`](code/models.py), [`code/evaluation.py`](code/evaluation.py) | Model integrations, fold evaluation and metric calculation. |
| [`code/data/prepared/`](code/data/prepared/), [`code/models/`](code/models/) | Prepared data and the five saved primary model configurations. |
| [`code/runs/experiment_01/`](code/runs/experiment_01/) | Primary fold assignments, predictions, metrics and timings. |
| [`code/runs/experiment_tuned/`](code/runs/experiment_tuned/), [`code/runs/calendar_2021/`](code/runs/calendar_2021/), [`code/runs/neural_comparison/`](code/runs/neural_comparison/) | Artifacts for the nested search, calendar holdout and neural comparison. |
| [`code/tests/`](code/tests/), [`code/README.md`](code/README.md) | Tests and further implementation details. |

In the primary run, [`predictions.csv`](code/runs/experiment_01/predictions.csv) stores one row per held-out product and model. It includes the true and predicted labels (`0` for `NORMAL`, `1` for `RISK`) and the risk score. [`metrics_by_fold.csv`](code/runs/experiment_01/metrics_by_fold.csv) stores the measurements for each model and fold. [`summary.csv`](code/runs/experiment_01/summary.csv) aggregates the folds, while [`stage_times_by_fold.csv`](code/runs/experiment_01/stage_times_by_fold.csv) separates shared processing operations from model fit and prediction timings recorded in the metrics. [`run_info.json`](code/runs/experiment_01/run_info.json) records configuration and provenance, including the environment and dataset and fold checksums.

## Team

| Name | Student ID |
| --- | --- |
| Võ Trí Khôi | ITCSIU24045 |
| Trương Minh Trí | ITCSIU24090 |
| Đồng Đức Dũng | ITCSIU24023 |
