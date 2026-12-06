# Appliance Review Risk

The current submission uses Python 3.11, a 64-bit JDK 17 for Weka, and the versions in `requirements.txt`. Retrieve the submitted paper at `../report.pdf`.

## Annual out-of-time study

From the submission folder, enter `code`. This PowerShell 7 example assumes a new Python environment. If Java is already detected by JPype, omit the `JAVA_HOME` line.

```powershell
Set-Location code
py -3.11 -m venv .venv
$python = (Resolve-Path .venv/Scripts/python.exe).Path
$env:JAVA_HOME = 'C:/path/to/jdk-17'
& $python -m pip install -r requirements.txt
& $python smoke_weka.py
```

On Linux or macOS, create the environment with `python3.11 -m venv .venv` and use `.venv/bin/python`. The launchers `run.cmd` and `run.sh` run the core program. `run.sh` also accepts `PROJECT_PYTHON`.

### Regenerate the paper and score a product

```powershell
& $python study_v5.py --verify runs/study_v5
& $python study_v5_report.py --output report_reproduced.pdf
& $python study_model.py predict --input data/demo_text_history.json --policy cost
```

The PDF builder reads prepared data, figures, metrics and checksum manifests. These two verification and PDF commands use the published evidence without Java, raw reviews or the optional MiniLM runtime.

```powershell
$history = Get-Content data/demo_text_history.json -Raw
Set-Content batch.json ('[' + $history + ']') -Encoding utf8
& $python study_model.py queue --input batch.json --limit 1 --policy cost

$weka = '--bundle', 'runs/study_v3_weka', '--predict', 'data/demo_history.json'
& $python study_weka.py @weka --model tree
& $python study_weka.py @weka --model logistic
```

The calibrated policy flags scores at or above 0.25. A queue limit caps the number selected. The calibrated Logistic model and its text encoder are under `runs/study_v5/deployment/`. The Weka binaries `DECISIONTREE.model` and `WEKA_LOGISTIC.model` are under `runs/study_v3_weka/`.

## Dataset, preparation and core experiment

The submission ZIP includes the pinned Appliances reviews and catalogue metadata under `data/raw/`, plus the Gift Cards review file for the transfer check. It also includes the 17,868-product clean dataset under `data/prepared/` and the ten original train/test splits, with corresponding base and sequence ARFF files, under `runs/experiment_01/`. The checked-out project folder may require a download for raw reviews and catalogue metadata.

```powershell
& $python fetch_data.py
$config = '--config', 'config.appliances.json'
$raw = '--raw', 'data/raw/Appliances.jsonl'
& $python main.py prepare @raw @config --out local_runs/prepared
$products = '--products', 'local_runs/prepared/products.csv.gz'
& $python main.py evaluate @products @config --out local_runs/cv
& $python main.py train @products @config --evaluation-run local_runs/cv --out local_runs/models
```

Use fresh output paths. `evaluate` runs ten stratified folds at product level and writes predictions, metrics, timings and ARFF files. The default model registry includes Weka J48 and CatBoost/XGBoost with and without PrefixSpan. `train` writes named binaries including `DECISIONTREE.model`. The prepared cohort can be used directly by setting `$products = '--products', 'data/prepared/products.csv.gz'`.

### Test relative and absolute paths

```powershell
$fold = 'runs/experiment_01/fold_01'
$opts = '--input-format', 'arff', '--models', 'j48', '--config', 'config.appliances.json'
$tr = "$fold/train_base.arff"
$te = "$fold/test_base.arff"
& $python main.py evaluate-split --train $tr --test $te @opts --out local_runs/relative
$absolute = Join-Path (Get-Location).Path 'local_runs/absolute'
& $python main.py evaluate-split --train (Resolve-Path $tr).Path --test (Resolve-Path $te).Path @opts --out $absolute
Get-FileHash local_runs/relative/predictions.csv, local_runs/absolute/predictions.csv
```

The two hashes should match. The published Windows and Ubuntu WSL replay records are under `runs/study_v5_replay/` and `runs/study_v5_posix/`. To run the complete delivery verification again on Windows with the project environment at `.venv`, execute `verify_submission.py --out local_verification.json`. The separate clean-install script uses a local wheel cache under `.downloads/`.

## Rebuild the research inputs

The ZIP contains the published metrics and bundle. To refit from the reviews, build the intermediate workspaces first. If the checkout has no catalogue file, add `--download-metadata` to the `study_data.py` command.

```powershell
& $python revision_data.py --out data/revision_workspace
& $python study_data.py --metadata data/raw/meta_Appliances.jsonl.gz --out data/study_workspace
& $python study_v5.py --out local_runs/annual
```

| Script | Role |
| --- | --- |
| `study_experiment.py`, `study_v3.py`, `study_v3_summary.py` | Matched cross-validation, paired branches and consolidated checks used in the paper. |
| `study_v3_transfer.py`, `study_v3_external.py` | Calendar, title-group and Gift Cards evaluation. The external script recognizes the raw Gift Cards file in the ZIP. |
| `study_v4.py` | Three-window fixed-vintage comparison used as a reference. |
| `study_v5_checks.py` | Learning curves, five-fold and paired controls, coverage and shadow scoring. |
| `study_v5_replay.py` | Weka binary reload, calibrated scores and relative versus absolute path verification. |
| `study_v5_review.py` | Probability and temporal checks, four-view sensitivity and the expanded MiniLM comparison. |
| `study_v5_report_support.py` | Raw field audit and Weka precision, recall and F1 verified on the saved folds. |

Rebuilding MiniLM specifically requires its optional encoder, tokenizer and ONNX Runtime. The published MiniLM metrics are already supplied for generating the PDF. The pinned weights are fetched by `study_minilm.py` or the `minilm` subcommand of `study_v5_review.py`.

## Build a submission

```powershell
& $python assemble_delivery.py --report ../report.pdf --out ../new_submission --zip ../new_submission.zip
```

Both destinations must be new. The ZIP uses the student IDs and names as its top-level folder and includes the checksum-verified original datasets. The folder mirror contains the report, program files, prepared data and model binaries. The raw reviews and ZIP stay outside Git history.
