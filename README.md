# Early Warning of Low Ratings in Amazon Appliances

**IT160IU Data Mining · Fall 2026 · Study v4**

This project scores an Amazon Appliances parent product after its first **10 valid reviews**. It predicts whether **at least two of reviews 11–15 will receive one or two stars**. The risk scores help prioritize products for manual review under a limited review budget.

The recommended **Logistic text** model achieved **0.5323 mean Average Precision (AP)** across 30 matched test folds. On the 10 locked test folds, reviewing the highest-ranked 5% of products yielded **75.0% precision** and found **20.1% of RISK products**. The saved bundle scores one product without downloading the raw review corpus.

[Research report](report.pdf) · [Quick start](#quick-start) · [Results](#results) · [Technical instructions](code/README.md#fixed-vintage-study) · [Pipeline specification](proposal/Pipeline-Final-Project-Data-Mining.md) · [v4 assessment](proposal/Danh_gia_Pipeline_va_Report_v4.md)

## Table of contents

- [Quick start](#quick-start)
  - [Set up the environment](#set-up-the-environment)
  - [Score a product](#score-a-product)
  - [Build a review queue](#build-a-review-queue)
  - [Run the Weka models](#run-the-weka-models)
- [Prediction task and dataset](#prediction-task-and-dataset)
  - [Create one example per parent product](#create-one-example-per-parent-product)
  - [Source and cleaning](#source-and-cleaning)
- [Pipeline and evaluation design](#pipeline-and-evaluation-design)
  - [Features and models](#features-and-models)
  - [Training and test boundaries](#training-and-test-boundaries)
  - [Exploratory experiments](#exploratory-experiments)
- [Results](#results)
  - [Matched ranking and Weka baselines](#matched-ranking-and-weka-baselines)
  - [Review budgets and alert policies](#review-budgets-and-alert-policies)
  - [Time and category transfer](#time-and-category-transfer)
  - [Fixed-vintage study](#fixed-vintage-study)
  - [Ablations and limitations](#ablations-and-limitations)
- [Reproduce the study](#reproduce-the-study)
  - [Regenerate the PDF](#regenerate-the-pdf)
  - [Prepare training data](#prepare-training-data)
  - [Rerun v3 evaluations](#rerun-v3-evaluations)
  - [Refit the deployment bundle](#refit-the-deployment-bundle)
- [Repository guide](#repository-guide)
- [Authors](#authors)

## Quick start

### Set up the environment

Use **64-bit Python 3.11**. Weka also requires a **64-bit JDK**. The v3 study used Windows 10, Python 3.11.0, Java 17.0.4.1 and Weka 3.9.7. The Python text-model prediction command uses the saved Python artifacts without starting Java.

Open PowerShell at the repository root. After changing to `code/`, run the remaining PowerShell examples from that directory.

```powershell
Set-Location .\code
py -3.11 -m venv .venv
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python -m unittest discover -s tests -v
```

For Weka, set `JAVA_HOME` to your installed JDK 17 directory if Java is not discovered automatically, then run `& $python smoke_weka.py`. On macOS or Linux, the corresponding interpreter path is `.venv/bin/python`. The [POSIX launcher](code/run.sh) supports the main CLI and accepts a `PROJECT_PYTHON` override. Its syntax was checked with Git Bash on Windows. Runtime validation was performed on Windows.

### Score a product

The default model in [bundle metadata](code/models_text/metadata.json) is `log_text`. Run the command with the [synthetic ten-review input](code/data/demo_text_history.json), or pass your own JSON file using the same schema.

```powershell
& $python study_model.py predict --bundle models_text --input data\demo_text_history.json --policy cost
```

The input is a JSON array of **exactly ten reviews for one parent product**, in strictly increasing timestamp order.

| Field | Required | Format and use |
| --- | --- | --- |
| `parent_asin` | Yes | Nonempty parent product ID shared by all ten reviews. |
| `asin` | Yes | Nonempty variant ID used to compute variant-level features. |
| `user_id` | Yes | Nonempty reviewer ID used to compute reviewer diversity. |
| `rating` | Yes | Numeric value in `1`, `2`, `3`, `4` or `5`. |
| `timestamp` | Yes | Integer Unix timestamp in UTC **milliseconds**, from 1996-01-01 inclusive to 2100-01-01 exclusive. |
| `title`, `text` | Optional | Review title and body. Missing text is treated as empty. |
| `verified_purchase` | Optional | Boolean purchase-verification flag. Missing flags contribute to the verification-availability features. |

The command prints one JSON object. The values below are rounded from the saved demo output.

```json
{
  "parent_asin": "DEMO-A",
  "model": "log_text",
  "p_risk": 0.3204,
  "policy": "cost",
  "threshold": 0.2569,
  "predicted_label": "RISK"
}
```

`p_risk` is the raw positive-class score. The decision is `RISK` when the score is at least the selected threshold. Available policies are `cost` (default), `half` (0.5) and `f2` (selected for the F2 measure). To enforce a fixed review budget across a collection of products, rank their scores and take the desired top fraction. To run the saved CatBoost comparison on the same input, add `--model cat_text`.

Keep `LOGISTIC_TEXT.joblib`, `CATBOOST_TEXT.cbm`, `REVIEW_TEXT_STACK.joblib` and `metadata.json` together in [`models_text/`](code/models_text/). The inference loader verifies the checksums of the artifacts it loads. Use serialized model files from a trusted project build.

### Build a review queue

Place each product's ten-review array inside a top-level JSON array. The queue scores each parent once, ranks by descending risk score and uses ascending parent ID for ties. `--limit` sets the maximum number of selected products. Add `--policy cost` to require the saved 3:1 threshold as well. Removing that option selects by rank and capacity alone.

```powershell
$reviews = @(Get-Content -Raw data\demo_text_history.json | ConvertFrom-Json)
$batchPath = Join-Path $env:TEMP 'it160iu_queue_demo.json'
ConvertTo-Json -InputObject (,$reviews) -Depth 6 | Set-Content -Encoding UTF8 $batchPath
& $python study_model.py queue --input $batchPath --limit 1 --policy cost
```

Each output item contains its rank, parent ID, score and selection flag. The batch summary reports how many products were scored and selected. Duplicate parent IDs invalidate the batch.

### Run the Weka models

The v3 Weka study exports both `DECISIONTREE.model` (J48) and `WEKA_LOGISTIC.model` (SimpleLogistic). Each takes the six numeric base features computed from a [history-only JSON object](code/data/demo_history.json). This format uses `parent_asin`, `history_ratings` and `history_timestamps_ms`, with ten entries in each history array.

```powershell
& $python study_weka.py --bundle runs\study_v3_weka --model tree --predict data\demo_history.json
& $python study_weka.py --bundle runs\study_v3_weka --model logistic --predict data\demo_history.json
```

The two models use the same feature order as the archived ARFF files. The ARFF class attribute `{NORMAL,RISK}` appears last. The exported tree has three leaves and depth two. [ARFF example](code/runs/experiment_01/fold_01/train_base.arff) · [Tree rules](code/runs/study_v3_weka/decision_tree.txt) · [Weka manifest](code/runs/study_v3_weka/manifest.json)

## Prediction task and dataset

### Create one example per parent product

A `parent_asin` can group several product variants. Each eligible parent contributes one example. The pipeline orders its valid reviews chronologically and forms the following windows.

| Window | Role |
| --- | --- |
| **Reviews 1–10** | Observed history used to build predictors at the decision point after review 10. |
| **Reviews 11–15** | Outcome window used to count ratings of one or two stars. The product is labeled `RISK` if this count is at least two, and `NORMAL` otherwise. |

For example, the observed history `[5, 5, 4, 5, 3, 5, 4, 2, 5, 1]` has mean rating 3.9 and a historical low-rating share of 0.2. If reviews 11–15 are `[4, 2, 5, 1, 4]`, their low-rating count is 2 and the outcome is `RISK`. The second window is used to evaluate the prediction.

### Source and cleaning

The main cohort uses the Appliances category of **Amazon Reviews’23**, pinned at revision `8625e87e5ec693ccba0a00931016df5e8884cab7`. The source downloader checks file size and SHA-256. The raw review file is about **886.39 MiB** and is downloaded locally. [Dataset documentation](https://amazon-reviews-2023.github.io/) · [Source manifest](code/data/prepared/source_manifest.json)

1. Validate nonempty parent, variant and reviewer IDs, star ratings and timestamps in the raw JSONL.
2. Deduplicate by parent, timestamp, variant, reviewer and rating.
3. Group reviews by parent and order them by timestamp. Exclude parents with fewer than 15 valid reviews and ambiguous timestamp ties in the first 15 reviews or at the review 15/16 boundary.
4. Save the first-ten history and the observed outcome in the prepared table. Reconcile derived feature workspaces against the locked cohort.

| Data checkpoint | Count |
| --- | ---: |
| Raw reviews | 2,128,605 |
| Duplicate events removed | 22,657 |
| Clean reviews | 2,105,948 |
| Parent products with valid reviews | 94,319 |
| Parents with fewer than 15 valid reviews | 76,439 |
| Parents excluded for ambiguous order | 12 |
| **Eligible labeled products** | **17,868** |
| `NORMAL` | 14,502 (81.16%) |
| `RISK` | 3,366 (18.84%) |

The [prepared product table](code/data/prepared/products.csv.gz) contains `parent_asin`, `history_ratings`, `history_timestamps_ms`, `future_low_count` and `label`. The history fields are aligned arrays of ten values. The [date table](code/data/prepared/product_dates.csv) provides the review 10 and review 15 timestamps for calendar validation. [Cleaning audit and distributions](code/data/prepared/data_profile.json)

## Pipeline and evaluation design

![Study v3 pipeline from pinned reviews through cross-fitted text, Logistic ranking and alert policies](code/runs/study_v3/pipeline.png)

### Features and models

| Representation | Inputs and role |
| --- | --- |
| **Base** | Six features from the observed history. Mean stars, low/middle/high star shares, last rating and elapsed days between reviews 1 and 10. |
| **Numeric context** | The six base features plus rating dispersion, recent ratings and low-count summaries, streak and gap measures, variant concentration, reviewer diversity, verification and text-length statistics. This representation has 28 columns. |
| **Text** | The 28 numeric columns plus ten learned text scores. Five document views cover all reviews, low-rated reviews, the last three reviews, titles and character n-grams from the last three reviews. The review-level learner supplies five summaries, including a maximum, mean, top-two mean, recent mean and low-review maximum. |
| **Weka** | J48 and SimpleLogistic on ARFF-formatted base features. The v3 screen uses three inner folds for its focused selector and evaluates Bagging(J48) as a comparator. |
| **Sequence analyses** | PrefixSpan tests whether ordered rating patterns add signal. A richer variant adds event-gap, verification and variant-change information. The shipped Logistic text model excludes these features. |

The document views use hashed word unigrams and bigrams or character 3–4 grams, with 32,768 bins per view. TF-IDF and a linear learner produce each score. Inside an outer training partition, cross-fitting produces text scores for products held out from each text fit. A text stack fitted on the outer training data scores the outer test products. The final Logistic learner standardizes its inputs. CatBoost receives the same predictor representation in the matched comparisons. [Feature definitions](code/study_features.py) · [Matched evaluation](code/study_experiment.py) · [Sequence implementation](code/prefixspan.py)

Raw IDs are used for grouping, joins and historical aggregates. The deployment feature set excludes lifetime rating summaries, helpful-vote totals, catalog snapshots, and fields from reviews 11 onward.

### Training and test boundaries

- **Matched evaluation.** Three stratified 10-fold splits use seeds 42, 43 and 44. The first repeat preserves the committed folds with seed 42. Within a fold, each comparison uses the same test parents. The v3 runs reproduce the Logistic text AP for all 30 folds and match the first repeat’s held-out scores for all 17,868 products. [Locked folds](code/runs/experiment_01/folds.csv) · [v3 manifest](code/runs/study_v3/manifest.json)
- **Statistical comparisons.** AP is averaged across folds. Paired AP differences use nominal 95% intervals with a correction for overlapping training sets. The results also list raw and Holm-adjusted p-values. Weka comparisons and the reported operating-policy tables use the 10 locked folds. [Contrast table](code/runs/study_v3/contrasts.csv)
- **Temporal evaluation.** For each UTC cutoff, a training parent’s review 15 must occur before the cutoff. A test parent’s review 10 must occur on or after it. Products that cross the boundary are excluded from that split. The study evaluates both overlapping forward holdouts and disjoint decision windows. [Time split code](code/study_v3_transfer.py)
- **Threshold evaluation.** Fold-specific cost and F2 thresholds are estimated from training-only predictions before evaluating the outer test fold. The deployment thresholds are derived from the first repeat’s complete out-of-fold predictions. The calendar analysis uses a separate threshold selected with pre-2018 data. [Policy implementation](code/study_v3.py) · [Saved thresholds](code/models_text/metadata.json)

### Exploratory experiments

The v3 follow-up tests whether new signals improve ranking on the same locked protocol. It evaluates an auxiliary review-rating learner on parent-indexed hashed terms, textual complaint scores and their disagreement with observed stars, a complaint lexicon, feature pruning, low-rating count interactions, a joint numeric and TF-IDF model, and frozen MiniLM embeddings. The auxiliary term counts come from **2,105,948 clean reviews** before fold-specific exclusions. Held-out parent reviews are excluded from the relevant text fit.

The study also tests sequence features, partial outcome labels, a title-cluster holdout as a product-family proxy, and a small transfer to a second category. Reported model explanations use standardized Logistic coefficients and permutation tests that shuffle whole rating or text feature blocks. [Auxiliary review learner](code/study_complaints.py) · [v3 ablation code](code/study_v3.py) · [Model explanations](code/runs/study_v3/group_permutation.csv)

## Results

### Matched ranking and Weka baselines

Average Precision measures ranking quality for the positive class. A constant score gives AP equal to prevalence, about **0.1884** in this cohort.

| Identical input representation | Logistic mean AP | CatBoost mean AP |
| --- | ---: | ---: |
| Six base features | 0.5117 | 0.5078 |
| Numeric context | 0.5145 | 0.5134 |
| Numeric context plus text | **0.5323** | 0.5295 |

Across 30 matched folds, text added **0.0178 AP** to Logistic context, with a nominal corrected 95% interval of **[+0.0116, +0.0241]**. CatBoost minus Logistic on the same text inputs was **−0.0028 AP**, with interval **[−0.0080, +0.0024]**. The predeclared promotion rule required CatBoost to gain at least 0.003 AP with a positive lower bound. The ranking blend had a mean of 0.5330, with a paired gain of 0.0006 over Logistic text and an interval that included zero. [Matched fold metrics](code/runs/study_cv/metrics.csv) · [Paired inference](code/runs/study_v3/contrasts.csv)

| Model on the 10 locked folds | Mean AP |
| --- | ---: |
| Weka J48 default | 0.3818 |
| Weka J48 export procedure | 0.3764 |
| Weka Bagging(J48) | 0.4456 |
| Weka SimpleLogistic | 0.5115 |
| Logistic text | **0.5326** |

The ten-fold Logistic mean of 0.5326 and the 30-fold mean of 0.5323 summarize different sets of test folds. [Weka fold metrics](code/runs/study_v3_weka/metrics.csv) · [Model comparison in the report](report.pdf)

### Review budgets and alert policies

A budget ranks products and selects a fraction of each test fold. Precision is the fraction of reviewed products labeled `RISK`. Recall is the fraction of all `RISK` products found at that budget.

| Logistic text budget | Mean precision | Mean recall |
| --- | ---: | ---: |
| 1% | 92.8% | 5.0% |
| 5% | 75.0% | 20.1% |
| 10% | 63.0% | 33.5% |
| 20% | 48.6% | 51.7% |
| 30% | 40.2% | 64.1% |

At 5% capacity, product resampling within test folds gave 95% intervals of **72.0%–78.4% precision** and **19.3%–21.0% recall**, conditional on the fitted scoring rules. [Budget results](code/runs/study_cv/budget.csv) · [Bootstrap intervals](code/runs/study_v3/operation.json)

The threshold evaluation uses the same recommended model and the ten locked folds. Cost is expressed in units per product, with a missed `RISK` product costing three units and a false alert costing one.

| Policy | Products flagged | Precision | Recall | Cost per product |
| --- | ---: | ---: | ---: | ---: |
| Fixed threshold 0.5 | 7.5% | 68.0% | 27.1% | 0.436 |
| Maximize F2 | 52.3% | 29.6% | 82.2% | 0.469 |
| Minimize 3:1 cost | 22.3% | 46.4% | 54.7% | **0.376** |
| Issue no alerts | 0.0% | — | 0.0% | 0.565 |

F2 favors recall and can exceed review capacity. The 3:1 policy lowered cost by about 33.5% relative to issuing no alerts. These cost comparisons depend on the assumed cost ratio. Sigmoid calibration gave Brier score 0.1211 versus 0.1210 for the raw scores in this evaluation. The bundle uses the raw scores and stores a cost threshold of approximately 0.2569. Warm prediction on the benchmark host took 11.04 ms at the median and 13.34 ms at the 95th percentile, with the model already loaded. [Fold-level policies](code/runs/study_v3/logistic_policies.csv) · [Calibration and cost uncertainty](code/runs/study_v3/operation.json) · [Latency measurements](code/models_text/latency.json)

### Time and category transfer

The time tests compare Logistic text with Logistic base. Each forward holdout tests decisions from January 1 of its cutoff year through the end of the data. The test sets overlap. In the three **disjoint** decision windows, each product contributes to one window.

| Test window | Products | Base AP | Text AP | Text − base AP | Nominal 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| 2018–2019 | 4,284 | 0.4570 | 0.4544 | −0.0026 | [−0.0175, +0.0121] |
| 2020–2021 | 5,318 | 0.5198 | 0.5320 | +0.0122 | [+0.0032, +0.0211] |
| 2022 onward | 2,247 | 0.5992 | 0.5979 | −0.0013 | [−0.0161, +0.0150] |

Across five overlapping holdouts, the AP differences ranged from −0.0070 to +0.0076 and every interval included zero. In the title-cluster holdout, the pooled gain was +0.0128 AP with a cluster-bootstrap interval of [+0.0069, +0.0203]. The small Gift Cards sensitivity used frozen Appliances models on 459 eligible products, including 41 RISK cases. AP was 0.4016 for the base model and 0.4856 for Logistic text. [Calendar scores](code/runs/study_v3_transfer/calendar.csv) · [Calendar intervals](code/runs/study_v3_transfer/intervals.csv) · [Cluster results](code/runs/study_v3_transfer/manifest.json) · [Gift Cards results](code/runs/study_v3_external/metrics.csv)

### Fixed-vintage study

V4 fitted the base, context and text models before each validation year and applied those same fitted models to that year's completed outcomes and the following test window. Validation AP selected the weight for a base–text score blend. Validation predictions also set the alert thresholds for the corresponding fitted scorer.

| Test window | Text weight | Text AP | Blend AP | Δ AP and nominal 95% interval |
| --- | ---: | ---: | ---: | --- |
| 2018–2019 | 0.50 | 0.4472 | 0.4592 | +0.0120 [+0.0039, +0.0198] |
| 2020–2021 | 0.25 | 0.5279 | 0.5259 | −0.0020 [−0.0095, +0.0059] |
| 2022 onward | 0.75 | 0.5973 | 0.6030 | +0.0057 [+0.0021, +0.0090] |

Intervals resample test months while leaving the fitted rules fixed. For the 2022+ text scorer, the fresh empirical threshold reduced 3:1 cost from **0.461 to 0.427** per product while increasing alerts from **19.2% to 33.8%**. All three intervals for the empirical blend-minus-text cost difference included zero. These windows were studied previously, and the saved Logistic text deployment bundle remains the primary scorer. [V4 metrics](code/runs/study_v4/metrics.csv) · [Paired month intervals](code/runs/study_v4/intervals.csv) · [Cohort coverage](code/runs/study_v4/coverage.json)

### Ablations and limitations

- **Text and feature cost.** The complaint score changed AP by −0.0005 after adding it to the full text model. The lexicon changed AP by +0.0008, with an interval including zero. The pruned four-view branch took 10.3 s per fold for its text stack and final fit, versus 36.4 s for the full stack alone in the matched v3 experiment. The AP difference was −0.0005, with a lower bound of −0.0039. This fell below the tolerated −0.001 AP margin for the faster branch. Some elastic-net fits reached their iteration limit. [Ablations and timings](code/runs/study_v3/variant_metrics.csv) · [Paired ablations](code/runs/study_v3/contrasts.csv)
- **MiniLM and sequence results.** Frozen MiniLM combined with numeric context reached 0.4970 AP on ten folds, compared with 0.5148 for its matched numeric context baseline. In the CatBoost sensitivity, rich sequence features changed AP by about −0.0001 when added after text. These exploratory features are excluded from the deployed text bundle. [MiniLM metrics](code/runs/study_v3_minilm/metrics.csv) · [Sequence contrasts](code/runs/study_v3/contrasts.csv)
- **Outcome coverage.** The main cohort covers about 18.9% of Appliances parents with valid reviews. The event-based target has a variable calendar horizon. Review 15 arrived a median of about 115 days after review 10, with a 90th percentile of about 456 days. Scores estimate the specified rating pattern, which can reflect product quality, customer expectations and other factors. [Outcome timing](code/runs/revision_diagnostics/outcome_delay_quartiles.csv) · [Error slices](code/runs/study_v3/logistic_slices.csv)
- **Benchmark interpretation.** The ten-fold Logistic AP was about 0.056 below the simulated latent-risk reference of 0.589. The simulation assumes a stationary product risk and conditionally independent reviews. Title groups and Gift Cards provide separate checks under different test populations. [Oracle simulation](code/runs/study_cv/oracle.json) · [Report discussion](report.pdf)

## Reproduce the study

### Regenerate the PDF

The report builder uses the published metrics, manifests and figures under `code/runs/` and the saved bundle metadata. This step requires the project Python environment and the published artifacts.

```powershell
& $python study_v4.py --verify runs\study_v4
& $python study_v3_report.py --study-v4 --output report_reproduced.pdf
```

### Prepare training data

These commands build the local workspaces used for model fitting and new v3 experiments. Start with the committed `data/prepared/` cohort and `runs/experiment_01/` fold artifacts. For the extraction commands, use the documented destinations when they are absent. If a complete workspace already exists, the downstream commands can reuse it.

```powershell
& $python fetch_data.py
& $python revision_data.py --out data\revision_workspace
& $python study_data.py --download-metadata --out data\study_workspace
& $python study_complaints.py --out data\study_workspace\complaints
```

`fetch_data.py` downloads or verifies the pinned review JSONL. `revision_data.py` rebuilds numeric context and outcome dates. `study_data.py` prepares the matched text features and partial outcomes, and downloads metadata for the title and catalog sensitivity analyses. `study_complaints.py` builds the parent-indexed term counts used in the auxiliary review learner. The raw review files, local workspaces, virtual environment and dependency downloads stay local. [Local file rules](.gitignore) · [Extraction details](code/README.md#revision-experiments)

With the prepared workspaces available, `study_v4.py --out runs/study_v4_rebuilt` reruns the three fixed-vintage windows and verifies the new evidence before publication. The original read-only verification and report commands work with the existing artifacts.

### Rerun v3 evaluations

Each `--out` must point to a fresh destination. These commands write separate run directories so the published evidence remains available. A one-fold check is useful after installing dependencies or rebuilding the workspaces.

```powershell
& $python study_v3.py --repeat 1 --fold 1 --out data\study_workspace\v3_smoke
& $python study_v3.py --repeat 1 --out data\study_workspace\v3_check_1
& $python study_v3.py --repeat 2 --out data\study_workspace\v3_check_2
& $python study_v3.py --repeat 3 --out data\study_workspace\v3_check_3
& $python study_v3_summary.py --parts data\study_workspace\v3_check_1 data\study_workspace\v3_check_2 data\study_workspace\v3_check_3 --out runs\study_v3_rebuilt
& $python study_weka.py --study-v3 --out runs\study_v3_weka_rebuilt
& $python study_v3_transfer.py --out runs\study_v3_transfer_rebuilt
& $python study_v3_external.py --out runs\study_v3_external_rebuilt
```

The v3 repeat runner reads the published `runs/study_cv/` settings and the locked folds. The summary checks all three complete repeats against the published `runs/study_cv/` and `runs/study_v3_weka/` inputs. The independent Weka and transfer commands write their own outputs. The report builder reads the published directory names under its `--code` root, so the `*_rebuilt` runs above can be compared separately with the original artifacts.

The Gift Cards command downloads the separate pinned review file into the local study workspace. The optional frozen MiniLM comparison uses ONNX Runtime with an AVX2-compatible CPU and a tokenizer. It downloads the pinned encoder to `.downloads/` and records the model and tokenizer checksums.

```powershell
& $python -m pip install --target .downloads\minilm-deps "onnxruntime==1.23.2" "tokenizers==0.22.1"
& $python study_minilm.py --package-dir .downloads\minilm-deps --out runs\study_v3_minilm_rebuilt
```

### Refit the deployment bundle

Fit with the prepared workspaces and a complete matched study. The default `--cv` input is the committed `runs/study_cv/` evaluation. The training command uses its out-of-fold scores to set the policy thresholds and writes a fresh pair of models plus the shared text stack.

```powershell
& $python study_model.py train --out models_text_rebuilt
& $python study_model.py predict --bundle models_text_rebuilt --input data\demo_text_history.json
& $python study_model.py benchmark --bundle models_text_rebuilt --out models_text_rebuilt\latency.json
```

To rebuild the matched evaluation as a separate run, use `study_experiment.py` with the same prepared workspaces and locked splits. Pass the new complete evaluation to `study_model.py train` via `--cv` if you want to fit a bundle from those scores.

```powershell
& $python study_experiment.py --repeats 3 --out runs\study_cv_rebuilt
& $python study_model.py train --cv runs\study_cv_rebuilt --out models_text_from_rebuilt_cv
```

The original five-model CLI also supports custom CSV/CSV.GZ product splits and explicit Weka ARFF splits. For example, run a J48 split against the archived ARFF example.

```powershell
$fold = (Resolve-Path .\runs\experiment_01\fold_01).Path
.\run.cmd evaluate-split --input-format arff --train (Join-Path $fold 'train_base.arff') --test (Join-Path $fold 'test_base.arff') --out runs\weka_split_check
```

Use disjoint parent products for independent train and test files. See the [technical README](code/README.md) for the earlier CatBoost/PrefixSpan, XGBoost and neural comparisons and their corresponding commands.

## Repository guide

| Location | Contents |
| --- | --- |
| [`report.pdf`](report.pdf) | Final v4 paper, including the matched comparisons, fixed-vintage evaluation and inference examples. |
| [`proposal/`](proposal/) | Assignment, proposal, pipeline and review audits. |
| [`code/data/prepared/`](code/data/prepared/) | Locked product cohort, source manifest, cleaning audit and key review timestamps. |
| [`code/models_text/`](code/models_text/) | Recommended Logistic text bundle, saved CatBoost comparator, shared text stack, thresholds and benchmark measurements. |
| [`code/runs/study_v3/`](code/runs/study_v3/) | Paired comparisons, feature ablations, alert-policy uncertainty, error slices, coefficients and report figures. |
| [`code/runs/study_v4/`](code/runs/study_v4/) | Fixed-vintage splits, validation weights, test scores, alert policies, month-bootstrap intervals and checksums. |
| [`code/runs/study_v3_weka/`](code/runs/study_v3_weka/) | J48 and SimpleLogistic exports, tree rules, inner-fold selection and test metrics. |
| [`code/runs/study_v3_transfer/`](code/runs/study_v3_transfer/) | Calendar scores, reliability bins, title-cluster holdouts and paired intervals. |
| [`code/runs/study_v3_minilm/`](code/runs/study_v3_minilm/), [`code/runs/study_v3_external/`](code/runs/study_v3_external/) | Optional frozen encoder and category transfer evidence. |
| [`code/study_v3.py`](code/study_v3.py), [`code/study_model.py`](code/study_model.py), [`code/study_v3_report.py`](code/study_v3_report.py) | Main v3 experiments, bundle training and inference, and PDF generation. |
| [`code/runs/study_cv/`](code/runs/study_cv/), [`code/runs/experiment_01/`](code/runs/experiment_01/) | Matched evaluation used by v3 and the original locked folds with product/ARFF examples. |
| [`code/tests/`](code/tests/) | Checks for preparation, temporal boundaries, fold isolation, model inputs and alert policies. |

## Authors

| Name | Student ID |
| --- | --- |
| Võ Trí Khôi | ITCSIU24045 |
| Trương Minh Trí | ITCSIU24090 |
| Đồng Đức Dũng | ITCSIU24023 |
