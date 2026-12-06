# Appliance Review Risk

## Fixed-vintage study

Run from `code` with the project Python environment. You can verify the published evidence and regenerate the PDF without fetching raw reviews.

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python study_v4.py --verify runs\study_v4
& $python study_v3_report.py --study-v4 --output report_reproduced.pdf
```

After preparing both local training workspaces, run `study_v4.py --out runs/study_v4_rebuilt` to rerun the chronological study into a fresh path. This runner uses the prepared product cohort, the v3 text cutoff as a comparison and the same held-out windows across its four scorers. The output records checksums for each training input and verifies the held-out metrics against the resulting scores.

To use the review queue, run `study_model.py queue --input batch.json --limit 10 --policy cost`. The JSON has an outer array with one ten-review array per product. Each parent ID must appear once. Without `--policy`, the scores and capacity determine selection. With a policy, selected products must also meet the saved threshold. For a one-product demo, wrap the contents of `data/demo_text_history.json` in an additional JSON array.

Use `assemble_delivery.py --study-v4 --report ../report.pdf --out ../new_submission` for a fresh folder with v4 evidence and checks. This mode verifies the published cohort, metric replay and bundled model checksums. Passing `--out` requires a new path.

## Follow-up study

The final paper reproduces from the archived metrics and graphics. From `code`, use `study_v3_report.py --output report_reproduced.pdf` with the project Python environment. To score the deployed Logistic text bundle, run `study_model.py predict --policy cost`. To score the second Weka export, run `study_weka.py --bundle runs/study_v3_weka --model logistic --predict data/demo_history.json` with JDK 17. The `--model tree` option selects the J48 export.

The third study tests new features against the locked matched-model study. The review-level auxiliary branch first prepares parent-indexed hashed terms from the pinned corpus. Each auxiliary fit sums counts for the allowable training parents and scores only the first ten reviews for a target parent. The lean-feature and auxiliary arms are exploratory. The deployed bundle uses the original Logistic text architecture and checksums.

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python study_complaints.py --out data\study_workspace\complaints
& $python study_v3.py --repeat 1 --out data\study_workspace\v3_part1
& $python study_v3.py --repeat 2 --out data\study_workspace\v3_part2
& $python study_v3.py --repeat 3 --out data\study_workspace\v3_part3
& $python study_weka.py --study-v3 --out runs\study_v3_weka
& $python study_v3_transfer.py --out runs\study_v3_transfer
& $python study_v3_summary.py --parts data\study_workspace\v3_part1 data\study_workspace\v3_part2 data\study_workspace\v3_part3 --out runs\study_v3
& $python study_v3_report.py --output report_reproduced.pdf
```

The commands use fresh output directories. On a checkout with the published artifacts present, use new destinations for reruns or regenerate the PDF directly from the published results. Prepare `data/revision_workspace` and `data/study_workspace` using the instructions below before new evaluations. `study_complaints.py --before ISO_UTC_DATE` creates a separate set of pre-cutoff review counts for any future auxiliary-model calendar evaluations. The published calendar experiments use the deployed Logistic architecture.

`study_v3_external.py --out runs/study_v3_external` performs the independent category sensitivity with the pinned Gift Cards reviews. `study_minilm.py --out runs/study_v3_minilm` runs the optional frozen text encoder with `onnxruntime==1.23.2` and `tokenizers==0.22.1`. It downloads the weights at the pinned revision to `.downloads` and checksums them in its manifest. Neither branch is required to load the deployment bundle. Keep all raw rows and workspaces local.

Use `sh run.sh` on Unix with a project `.venv/bin/python`, or set `PROJECT_PYTHON` to an explicit interpreter path. The POSIX launcher syntax was checked with Git Bash on Windows. Linux execution remains unverified.

## Matched-feature text study

The current report uses the matched-feature models in `runs/study_*`. The earlier
benchmarks and their model bundles are available for inspecting the isolated
historical, context, and sequence comparisons.

PowerShell examples below assume the working directory is `code`.

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python study_model.py predict --policy cost
& $python study_model.py predict --model cat_text --policy half
& $python study_weka.py --predict data\demo_history.json
& $python study_report.py --output report_reproduced.pdf
```

The prediction example uses `data/demo_text_history.json`, an array of ten
synthetic reviews with `parent_asin`, `asin`, `user_id`, `rating`, and UTC millisecond
`timestamp`. Optional `title`, `text`, and Boolean `verified_purchase` supply
text and review context. The default model is in `models_text/metadata.json`.
The bundles omit sequence and snapshot features. The cost policy uses a
stored threshold trained on out-of-fold scores under a 3:1 error cost
assumption. To implement an exact review budget, sort a batch by the returned
scores and take the desired top fraction. Load serialized artifacts only from
a trusted project build.

To regenerate the study, first build the pinned raw and revision workspaces
described below. The catalog URL and checksum are recorded in the study manifest.
Use mutually distinct fresh output paths for reruns.

```powershell
& $python study_data.py --download-metadata --out data\study_workspace
& $python study_weka.py --out runs\study_weka_rebuilt
& $python study_experiment.py --out runs\study_cv_rebuilt
& $python study_transfer.py --out runs\study_transfer_rebuilt
& $python study_embeddings.py --out runs\study_embeddings_rebuilt
& $python study_figures.py --cv runs\study_cv_rebuilt --out runs\study_figures_rebuilt
& $python study_model.py train --cv runs\study_cv_rebuilt --out models_text_rebuilt
& $python study_model.py benchmark --bundle models_text_rebuilt --out models_text_rebuilt\latency.json
```

Use JDK 17 and set `JAVA_HOME` when necessary. The nested Weka results and the
Step 2 export are in `runs/study_weka/`. The project was checked on Windows.
For the quickest CV integration check use `--fold 1 --repeats 1`.
Independent workers can use `--part REPEAT FIRST_FOLD LAST_FOLD` with disjoint
fold ranges. Combine their output directories in order with
`study_merge.py --part PATH_1 PATH_2 ... --out runs/study_cv_rebuilt`.
The PDF builder reads the canonical archived names. Rebuilt runs can be
compared separately without replacing those archives. Keep
`data/study_workspace/` and `data/revision_workspace/` local.

IT160IU Data Mining, Fall 2026. Given ten observed reviews for an Amazon
Appliances parent product, estimate whether at least two of the next five
reviews will have one or two stars.

## Windows setup

Use 64-bit Python 3.11 and a 64-bit JDK. If the JVM is not found, set
`JAVA_HOME` to the installed JDK. Native packages can require Microsoft's
Visual C++ runtime. The primary run used Windows 10, Python 3.11.0, Java
25.0.4.1, and bundled Weka 3.9.7. Run this from `code`.

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe smoke_weka.py
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`run.cmd` locates the project interpreter without changing the caller's
working directory. User paths are relative to the caller. The default
`config.json` is relative to `main.py`. Each `--out` must be a new location.
Outputs are staged before publication.

## Reproduce the full experiment

The input actually used for assessment is
`data/prepared/products.csv.gz`. The raw source revision, SHA-256 and
timestamp assumptions are in `source_manifest.json`. Rebuild the source
and rerun the evaluation from `code` as follows.

```powershell
& .\.venv\Scripts\python.exe fetch_data.py
.\run.cmd prepare --raw data\raw\Appliances.jsonl --config config.appliances.json --source-url 'https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/8625e87e5ec693ccba0a00931016df5e8884cab7/raw/review_categories/Appliances.jsonl' --out data\rebuilt
.\run.cmd evaluate --products data\prepared\products.csv.gz --config config.appliances.json --folds-file runs\experiment_01\folds.csv --out runs\reproduced
.\run.cmd train --products data\prepared\products.csv.gz --evaluation-run runs\reproduced --out models_rebuilt
```

Model IDs are `j48`, `catboost`, `catboost_prefixspan`, `xgboost` and
`xgboost_prefixspan`. Select a subset with `--models`. `evaluate --fold 1`
runs just the first fold. `evaluate --tune` runs separate nested boosting
search over nine candidates and three inner folds per family.

## Separate train and test files

From the directory **containing** `code`, use different train and test paths.
The products mode fits all five configurations. The ARFF mode fits Weka J48.

```powershell
.\code\run.cmd evaluate-split --train .\code\runs\experiment_01\fold_01\train_products.csv.gz --test .\code\runs\experiment_01\fold_01\test_products.csv.gz --config .\code\config.appliances.json --out .\split_relative
$fold = (Resolve-Path '.\code\runs\experiment_01\fold_01').Path
.\code\run.cmd evaluate-split --train (Join-Path $fold 'train_products.csv.gz') --test (Join-Path $fold 'test_products.csv.gz') --config .\code\config.appliances.json --out .\split_absolute
.\code\run.cmd evaluate-split --input-format arff --train (Join-Path $fold 'train_base.arff') --test (Join-Path $fold 'test_base.arff') --out .\split_weka
```

Products CSV or CSV.GZ columns are
`parent_asin,history_ratings,history_timestamps_ms,future_low_count,label`.
ARFF expects the six base numeric attributes and the nominal class
`{NORMAL,RISK}` last. Explicit split results assess the user-provided partition.

## Load an existing model

```powershell
.\run.cmd predict --model catboost_prefixspan --model-dir models --input data\demo_history.json
```

The five binaries are in `models` alongside feature metadata, the final
sequence vocabulary and save/load verification examples. Copy the entire
model folder together. A successful prediction prints one JSON object.

## Evidence

- `data_profile.json` shows review and product counts, class balance and
  distributions. `product_dates.csv` stores the tenth and fifteenth event times.
- `folds.csv` and `predictions.csv` record the common held-out product partitions
  and raw risk scores. `summary.csv` and `paired_deltas.csv` underpin the report.
- `metrics_by_fold.csv` and `stage_times_by_fold.csv` separate model fit,
  prediction and reusable pipeline operations.
- `run_info.json` records the configuration, environment and result checksums.
  `verification.json` records checks from fresh processes and external paths.
  `clean_install.json` records an independent installation check.

The fixture generated by `make_fixture.py` verifies 347 raw rows, 345 clean
reviews and 20 modeled products. Its full run produces 100 predictions and
50 model-fold metric rows. Experimental conclusions use Appliances reviews.

## Extended experiments

The fixed run is `runs/experiment_01`. The tuned run reuses its outer partitions
and saves inner-search decisions. The separate calendar diagnostic uses the
2021-01-01 UTC cutoff, requiring the latest training label event to precede it.
The neural run stores per-fold refitted PyTorch states, scaling statistics, and
its inner epoch-validation logs. Tree and neural controls receive matching
historical inputs for the Conv1D comparison.

```powershell
.\run.cmd evaluate --products data\prepared\products.csv.gz --config config.appliances.json --folds-file runs\experiment_01\folds.csv --tune --out runs\tune_reproduced
.\run.cmd train --products data\prepared\products.csv.gz --evaluation-run runs\tune_reproduced --out models_tune_rebuilt
& .\.venv\Scripts\python.exe calendar_split.py --out runs\calendar_reproduced
& .\.venv\Scripts\python.exe -m pip install -r requirements-neural.txt
& .\.venv\Scripts\python.exe neural_extensions.py --out runs\neural_reproduced
```

The primary report can be regenerated from the archived result directories.

```powershell
& .\.venv\Scripts\python.exe build_report.py --tuned runs\experiment_tuned --temporal runs\calendar_2021 --neural runs\neural_comparison --output report_reproduced.pdf
```

## Revision experiments

The original commands and artifacts remain available. The revised experiment keeps the original cohort and first ten folds. It adds two paired repeats for prespecified comparisons, including the original PrefixSpan contrasts. Use a fresh directory for each regenerated run.

The Weka screening was verified on a 64-bit **JDK 17.0.4.1** and Weka **3.9.7**. JDK 17 is the lowest release tested for the revision. Set `JAVA_HOME` before starting Python. On macOS or Linux, create an environment with `python3.11 -m venv .venv`, use `.venv/bin/python` for Python commands and invoke `.venv/bin/python main.py` in place of `run.cmd`. The supplied optional PyTorch requirement is a Windows-specific wheel.

| Command | Main inputs | Output |
| --- | --- | --- |
| `prepare` | Raw JSONL and source configuration | Five-column product file, source audit and statistics. |
| `evaluate` | Product file and optional fixed fold assignment | Fold metrics, held-out scores and model settings. |
| `evaluate-split` | Explicit train and test files (products or ARFF) | Metrics for the supplied test set. |
| `train` | Product file and a complete evaluation run | Five method-named binaries plus inference metadata. |
| `predict` | Saved model and a ten-review history | One JSON risk score, threshold and decision. |

Run the following from `code` in PowerShell. These commands fit the full revision, including nested training for text, calibration and model selection. The Weka and original-sequence screens reuse archived data and can run independently of the new raw extraction.

```powershell
& .\.venv\Scripts\python.exe fetch_data.py
& .\.venv\Scripts\python.exe revision_data.py --out data\revision_workspace
& .\.venv\Scripts\python.exe revision_weka.py --out runs\revision_weka_rebuilt
& .\.venv\Scripts\python.exe revision_weka.py --export-best runs\revision_weka_rebuilt --out models_weka_rebuilt
& .\.venv\Scripts\python.exe revision_legacy_repeat.py --out runs\revision_legacy_rebuilt
& .\.venv\Scripts\python.exe revision_experiment.py --out runs\revision_cv_rebuilt
& .\.venv\Scripts\python.exe revision_diagnostics.py calendar --out runs\revision_calendar_rebuilt
& .\.venv\Scripts\python.exe revision_diagnostics.py diagnostics --run runs\revision_cv_rebuilt --out runs\revision_diagnostics_rebuilt
& .\.venv\Scripts\python.exe revision_model.py train --run runs\revision_cv_rebuilt --out models_revised_rebuilt
```

For a one-fold integration check, use `revision_experiment.py --fold 1 --repeats 1 --out runs/revision_smoke`. The reported configurations use three full paired repeats. The extracted workspace contains intermediate text and stays local. The saved revised model can run independently of the raw dataset or extraction workspace.

```powershell
& .\.venv\Scripts\python.exe revision_model.py predict --bundle models_revised --input data\revision_demo.json --policy f2
& .\.venv\Scripts\python.exe revision_report.py --output revised_report.pdf
```

The revised prediction command accepts ten raw review objects sorted by timestamp. Each has `parent_asin`, `asin`, `user_id`, `rating` and `timestamp`. It can also use `title`, `text` and `verified_purchase`. Keep both model artifacts and `metadata.json` together. Load the serialized text artifact only from a trusted build.

The report builder reads the archived revision run directories. In the submission, `runs/revision_package_verification.json` records the tested JDK and Python versions, model outputs after reload and matching relative and absolute path results.

On Windows, a deeply nested checkout can exceed the path limit while pip extracts native dependency files. A short checkout or virtual-environment path keeps those filenames within the limit.
