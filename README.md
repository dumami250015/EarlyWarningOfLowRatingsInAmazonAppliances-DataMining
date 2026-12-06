# Early Warning of Low Ratings in Amazon Appliances

**IT160IU Data Mining · Fall 2026 · Final release (Study v5)**

The project scores an Amazon Appliances parent product after its first **10 valid reviews**. It predicts whether **at least two of reviews 11–15 will receive one or two stars**, so a reviewer with limited capacity can prioritize the highest-risk products.

The released scorer is **Logistic regression with cross-fitted review text and chronological sigmoid calibration**. It reached **0.5326 mean Average Precision (AP)** on the 10 shared test folds, compared with **0.3818** for default Weka J48. Reviewing the top 5% captured **20.1% of RISK products** at **75.0% precision**. The released bundle scores products using the supplied model files.

[Research report](report.pdf)

## Table of contents

- [Quick start](#quick-start)
  - [Set up the environment](#set-up-the-environment)
  - [Score a product](#score-a-product)
  - [Build a review queue](#build-a-review-queue)
  - [Run the Weka models](#run-the-weka-models)
- [Prediction task and dataset](#prediction-task-and-dataset)
- [Pipeline and evaluation](#pipeline-and-evaluation)
- [Results](#results)
  - [Matched cross-validation](#matched-cross-validation)
  - [Annual out-of-time evaluation](#annual-out-of-time-evaluation)
  - [Alert costs and review capacity](#alert-costs-and-review-capacity)
  - [Limitations](#limitations)
- [Reproduce the project](#reproduce-the-project)
  - [Verify the evidence and rebuild the report](#verify-the-evidence-and-rebuild-the-report)
  - [Run the core assignment pipeline](#run-the-core-assignment-pipeline)
  - [Refit the annual study](#refit-the-annual-study)
  - [Recalibrate the released bundle](#recalibrate-the-released-bundle)
- [Submission package](#submission-package)
- [Repository guide](#repository-guide)
- [Authors](#authors)

## Quick start

### Set up the environment

Use **64-bit Python 3.11** and the pinned dependencies in `code/requirements.txt`. Set up **64-bit JDK 17** for Weka commands. On Windows, use a short checkout or extraction path if your system enforces the path-length limit.

Run these commands from the repository or submission root in PowerShell 7. The examples that follow run from `code/`.

```powershell
Set-Location code
py -3.11 -m venv .venv
$python = (Resolve-Path .venv/Scripts/python.exe).Path
& $python -m pip install -r requirements.txt
& $python -m pip check
```

When you use Weka, set `JAVA_HOME` to your installed JDK directory if Java is unavailable, then run `& $python smoke_weka.py`. On Linux or macOS, use `python3.11 -m venv .venv` and call `.venv/bin/python`. From `code/`, the POSIX launcher can also be invoked with `sh run.sh`. [Pinned dependencies](code/requirements.txt) · [Platform and Weka setup](code/README.md#annual-out-of-time-study)

### Score a product

The default scorer uses the calibrated model in `runs/study_v5/deployment/`. Use the bundled example to test it without the raw corpus or a Java session.

```powershell
& $python study_model.py predict --input data/demo_text_history.json --policy cost
```

For your own input, supply a JSON array of exactly ten reviews for one parent product in strictly increasing timestamp order.

| Field | Required | Format |
| --- | --- | --- |
| `parent_asin` | Yes | Nonempty parent ID shared by all ten reviews. |
| `asin`, `user_id` | Yes | Nonempty variant and reviewer IDs. |
| `rating` | Yes | One of 1, 2, 3, 4 or 5. |
| `timestamp` | Yes | Integer Unix timestamp in UTC **milliseconds**, from 1996-01-01 inclusive to 2100-01-01 exclusive. |
| `title`, `text` | Optional | Review title and body. Missing text is treated as empty. |
| `verified_purchase` | Optional | Boolean purchase-verification flag. The model records whether verification is known. |

The demo produces `p_risk ≈ 0.371789` and `predicted_label = RISK` under the cost policy. The available policies are `cost` (0.25), `half` (0.50) and `f2` (about 0.1326 for this bundle). An alert is issued when the calibrated probability reaches the selected threshold. [Demo input](code/data/demo_text_history.json) · [Bundle metadata](code/runs/study_v5/deployment/metadata.json)

### Build a review queue

Wrap each product’s ten-review array in an outer JSON array. Use one entry per parent product. The queue sorts by descending risk and breaks ties by ascending parent ID.

```powershell
$history = Get-Content data/demo_text_history.json -Raw
$batch = Join-Path $env:TEMP 'it160iu_queue_demo.json'
Set-Content -LiteralPath $batch -Value ('[' + $history + ']') -Encoding utf8
& $python study_model.py queue --input $batch --limit 1 --policy cost
```

`--limit` caps the number selected. With `--policy cost`, a product must also meet the 0.25 cutoff. Omit the policy to select by rank and capacity. The output includes the ranked products, scores, selection flags and selected count. [Verified prediction and queue outputs](code/runs/study_v5_replay/verification.json)

### Run the Weka models

Run Weka J48 (`DECISIONTREE.model`) or Weka SimpleLogistic (`WEKA_LOGISTIC.model`) with the history-only JSON format. This format contains `parent_asin`, `history_ratings` and `history_timestamps_ms`.

```powershell
& $python study_weka.py --bundle runs/study_v3_weka --model tree --predict data/demo_history.json
& $python study_weka.py --bundle runs/study_v3_weka --model logistic --predict data/demo_history.json
```

Both binaries and their serialized ARFF headers use the six numeric base features. The last ARFF attribute declares the class as `{NORMAL,RISK}`. [History-only input](code/data/demo_history.json) · [Example ARFF](code/runs/experiment_01/fold_01/train_base.arff) · [Weka binaries and evaluation files](code/runs/study_v3_weka/)

## Prediction task and dataset

Each eligible `parent_asin` contributes one example. Reviews 1–10 supply all predictors. Reviews 11–15 determine the label. A product is `RISK` if at least two of those five reviews have one or two stars and `NORMAL` otherwise. The decision is made at review 10, while the label becomes available at review 15.

The source is the Appliances category of **Amazon Reviews’23**, pinned at revision `8625e87e5ec693ccba0a00931016df5e8884cab7`. The pipeline validates IDs, ratings and timestamps, removes duplicate review events and excludes parents with too few valid reviews or ambiguous ordering within the label window or at its boundary. [Dataset documentation](https://amazon-reviews-2023.github.io/) · [Pinned source and checksum](code/data/prepared/source_manifest.json)

| Data checkpoint | Count |
| --- | ---: |
| Raw reviews | 2,128,605 |
| Duplicate review events removed | 22,657 |
| Clean reviews | 2,105,948 |
| Parent products with valid reviews | 94,319 |
| Parents with fewer than 15 valid reviews | 76,439 |
| Parents excluded for ambiguous review order | 12 |
| **Labeled products** | **17,868** |
| `NORMAL` | 14,502 |
| `RISK` | 3,366 (18.84%) |

The prepared product table contains the ten observed ratings and timestamps, the future low-rating count and the label. A separate date table records the timestamps of reviews 10 and 15 for time-based splits. [Prepared products](code/data/prepared/products.csv.gz) · [Product dates](code/data/prepared/product_dates.csv) · [Cleaning audit](code/data/prepared/data_profile.json)

## Pipeline and evaluation

| Component | What it does |
| --- | --- |
| **Base features** | Six numeric inputs from the first ten reviews. These include rating mean, low/neutral/high rating shares, the last rating and the elapsed time between reviews 1 and 10. |
| **Weka models** | Fit J48 and SimpleLogistic on six numeric features through ARFF. |
| **PrefixSpan** | Mine ordered low, middle and high rating patterns from each training fold. Encode matches as binary features for the CatBoost and XGBoost comparisons. |
| **Numeric context and text** | Extend the base to 28 numeric features and add 10 learned text scores. The final Logistic model standardizes its inputs. |
| **Calibration and alerts** | Fit a sigmoid on chronological calibration data and use calibrated probabilities for the 0.25 cost rule or capacity-limited ranking. |

The text stack learns from word and character n-grams transformed with TF-IDF. Cross-fitting produces the training scores used by the final classifier. The test products are scored with text components fitted solely on the corresponding training partition. Reviews after the first ten, including the outcome window, supply no inference features. [Core evaluation](code/evaluation.py) · [PrefixSpan implementation](code/prefixspan.py) · [Text features and cross-fitting](code/study_features.py)

The main comparison uses 10 stratified folds at product level. The broader Logistic versus CatBoost comparison uses three repeats of 10 paired folds. The annual study applies a separate chronological design that uses review 15 to determine when a label is available. [Saved fold assignments](code/runs/experiment_01/folds.csv) · [Matched study](code/runs/study_cv/) · [Annual study code](code/study_v5.py)

## Results

AP measures ranking quality for the `RISK` class. A constant score gives AP equal to the positive-class prevalence of about **0.1884** on the main labeled cohort.

### Matched cross-validation

| Model | Mean AP on the 10 shared folds |
| --- | ---: |
| Default Weka J48 | 0.3818 |
| Bagged Weka J48 | 0.4456 |
| Weka SimpleLogistic | 0.5115 |
| **Logistic text** | **0.5326** |

Across the 30 paired splits, Logistic text averaged **0.5323 AP**, compared with **0.5295** for CatBoost on matched text inputs. Text improved Logistic over its six-feature base by **0.0206 AP**. The CatBoost-minus-Logistic difference was **−0.0028 AP** with a corrected 95% interval of **[−0.0080, +0.0024]**. Rich sequence features added about **−0.0001 AP** to CatBoost text, with an interval that included zero. [Fold metrics](code/runs/study_cv/metrics.csv) · [Paired comparisons](code/runs/study_v3/contrasts.csv) · [Weka audit](code/runs/study_v5_report_evidence/weka_folds.csv)

### Annual out-of-time evaluation

The annual replay scores **14,655 distinct products**, including **2,893 RISK products**, across seven origins from 2016 through 2022+. For each origin, fitting uses outcomes complete before January 1 of the previous year. Calibration uses decisions from that previous year whose outcomes are complete before the origin. The last test window covers decisions from January 2022 onward. Test periods are disjoint, and the mixture weights are chosen inside the fit partition.

| Scorer | Pooled AP | Paired ΔAP vs Base | 95% interval |
| --- | ---: | ---: | --- |
| Base | 0.5006 | — | — |
| Numeric context | 0.5008 | +0.0001 | [−0.0048, +0.0056] |
| Full Logistic text | 0.5051 | +0.0045 | [−0.0024, +0.0112] |
| Pruned numeric | 0.5034 | +0.0027 | [+0.0003, +0.0054] |
| Lean | 0.5098 | +0.0092 | [+0.0028, +0.0157] |
| Base–text mixture | 0.5088 | +0.0082 | [+0.0032, +0.0129] |

Lean and the mixture are candidates for prospective validation. The release uses full Logistic text, with the scorer fitted on **14,317** products and the sigmoid fitted on a separate chronological cohort of **2,247** products. The paired intervals resample decision months within origins while holding fitted models fixed. [Annual metrics](code/runs/study_v5/metrics.csv) · [Paired intervals](code/runs/study_v5/intervals.csv) · [Released cohort metadata](code/runs/study_v5/deployment/metadata.json)

### Alert costs and review capacity

A false alert costs one unit and a missed `RISK` product costs three. This loss ratio gives a threshold of **0.25** for calibrated probabilities. Under the annual replay, this policy reduced pooled cost by **0.1794 units per product** versus no alerts. The reduction was **0.0072** versus the archived cross-validation cutoff. These comparisons are conditional on the stated costs. [Annual policy intervals](code/runs/study_v5/intervals.csv)

A capacity limit answers a different question. On the 10 shared folds, the top 5% reached **75.0% precision** and **20.1% recall**, and the top 1% reached **92.8% precision** and **5.0% recall**. Tight budgets concentrate likely positives while missing more of the risky products. [Budget metrics](code/runs/study_cv/budget.csv)

### Limitations

- The target is defined by the next five reviews, so the calendar time to a confirmed label varies across products. Products with incomplete follow-up remain outside the main labeled comparison.
- The time windows are retrospective. The path and queue checks verify that the software runs, while evaluation on a new cohort would measure future performance.
- The Gift Cards transfer check has 459 eligible products and 41 RISK cases. It is a small sensitivity analysis. [Outcome coverage](code/runs/study_v5/coverage.json) · [Gift Cards evaluation](code/runs/study_v3_external/metrics.csv)

## Reproduce the project

### Verify the evidence and rebuild the report

Use the bundled result files and the standard Python environment. These commands use the saved evidence, so they can run without the raw source files, Java or the optional MiniLM runtime.

```powershell
& $python -m unittest discover -s tests -v
& $python study_v5.py --verify runs/study_v5
& $python study_v5_report.py --output report_reproduced.pdf
```

### Run the core assignment pipeline

Run `fetch_data.py` to download or verify the pinned raw JSONL. The core CLI supports preparation, 10-fold evaluation and model export. Point every `--out` at a fresh path.

```powershell
& $python fetch_data.py
$config = '--config', 'config.appliances.json'
& $python main.py prepare --raw data/raw/Appliances.jsonl @config --out local_runs/prepared
$products = '--products', 'local_runs/prepared/products.csv.gz'
& $python main.py evaluate @products @config --out local_runs/cv
& $python main.py train @products @config --evaluation-run local_runs/cv --out local_runs/models
```

Use `data/prepared/products.csv.gz` as the product input if you want to start from the supplied cohort. The CLI also accepts separate train and test files. The Weka example below uses the first fold’s ARFF files.

```powershell
$fold = 'runs/experiment_01/fold_01'
& $python main.py evaluate-split --input-format arff --models j48 @config --train "$fold/train_base.arff" --test "$fold/test_base.arff" --out local_runs/weka_split
```

[Core commands and relative/absolute path examples](code/README.md#dataset-preparation-and-core-experiment)

### Refit the annual study

Build the local feature workspaces from the pinned reviews and the prepared cohort. In a Git checkout without the catalogue metadata, `--download-metadata` fetches it. The submission ZIP already includes the file at the default location.

```powershell
& $python fetch_data.py
& $python revision_data.py --out data/revision_workspace
& $python study_data.py --download-metadata --out data/study_workspace
& $python study_v5.py --out local_runs/annual
```

The new run writes results to its own folder. To score with its calibrated model, pass `--bundle local_runs/annual/deployment` to `study_model.py predict`. See the technical instructions for the path replay, additional diagnostics and optional MiniLM experiments. [Research rebuild instructions](code/README.md#rebuild-the-research-inputs)

### Recalibrate the released bundle

Supply a JSON array of completed examples. Each record has `history` (the same ten-review array used for scoring), `t15_ms` (the timestamp of the fifteenth review in UTC milliseconds) and `label` (`NORMAL` or `RISK`). Use one record per parent and include both classes. The decision must fall on or after the start of the calibration window, and the fifteenth review must be observed by its end.

```powershell
& $python study_model.py recalibrate --input labeled_batch.json --since 2024-01-01T00:00:00Z --as-of 2024-07-01T00:00:00Z --out local_runs/recalibrated
& $python study_model.py predict --bundle local_runs/recalibrated --policy cost
```

The command writes a new directory containing the original estimator and text stack, an updated sigmoid and calibration scores. Assess the updated probabilities and alert volumes on a subsequent cohort before using that bundle.

## Submission package

`IT160IU-submission.zip` is a generated local artifact excluded from Git. It has one top-level directory named with the three student IDs and names, containing `report.pdf` and `code/`. The ZIP includes the pinned Appliances review JSONL, Appliances catalogue metadata and Gift Cards reviews, as well as the cleaned cohort, all ten train/test splits with product CSVs and base/sequence ARFFs, executable scripts and trained model files. Completing the split exports preserves the saved fold assignments and checks the base ARFF files against the originals.

To build a fresh package from Git, use the same Appliances review and catalogue files as in [Refit the annual study](#refit-the-annual-study). The packager also accepts the pinned Gift Cards file either under `data/raw/` or in `data/study_workspace/`. If it is missing, run `study_v3_external.py --out local_runs/gift_cards` to fetch and verify it. Choose unused destinations for the package.

```powershell
& $python assemble_delivery.py --report ../report.pdf --out ../new_submission --zip ../new_submission.zip
```

The final submission was checked from an extracted ZIP on Windows. The raw reviews reproduced the prepared cohort and dates byte for byte. The program generated new `DECISIONTREE.model` and `CATBOOST_PREFIXSPAN.cbm` binaries, reproduced predictions with relative and absolute paths, passed 27 tests, and rebuilt the report with the same text. [Packaging script](code/assemble_delivery.py) · [Submission instructions](code/README.md#build-a-submission) · [Files excluded from Git](.gitignore)

## Repository guide

| Location | Role |
| --- | --- |
| [`code/main.py`](code/main.py) | Prepare datasets, run cross-validation, evaluate given splits, train binaries and score a history. |
| [`code/study_model.py`](code/study_model.py) | Score products, build the queue and recalibrate the released Logistic bundle. |
| [`code/runs/study_v5/deployment/`](code/runs/study_v5/deployment/) | Released estimator, fitted text stack, calibration parameters and checksums. |
| [`code/runs/study_v3_weka/`](code/runs/study_v3_weka/) | Named J48 and SimpleLogistic binaries, configuration and fold metrics. |
| [`code/data/prepared/`](code/data/prepared/) | Clean product cohort, decision dates and source manifests. |
| [`code/runs/experiment_01/`](code/runs/experiment_01/) | Original fold assignments, results and ARFF inputs. The submission builder completes all split exports in the package. |
| [`code/runs/study_v5/`](code/runs/study_v5/) | Annual predictions, cohorts, metrics, weights and alert comparisons. |
| [`code/study_v5_report.py`](code/study_v5_report.py), [`code/study_v5_report_support.py`](code/study_v5_report_support.py) | Build the current PDF and verify its raw-field and Weka evidence. |
| [`code/tests/`](code/tests/) and [`code/README.md`](code/README.md) | Test suite and detailed environment, runtime and reproduction instructions. |

## Authors

| Name | Student ID |
| --- | --- |
| Võ Trí Khôi | ITCSIU24045 |
| Trương Minh Trí | ITCSIU24090 |
| Đồng Đức Dũng | ITCSIU24023 |
