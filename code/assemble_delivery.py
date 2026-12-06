"""Assemble the submission folder and optionally add the source data to a ZIP."""
import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from pypdf import PdfReader

from data_io import read_json, sha256_file, staged_output
from models import REGISTRY

ROOT = Path(__file__).resolve().parent
GROUP = "ITCSIU24045_VoTriKhoi_ITCSIU24090_TruongMinhTri_ITCSIU24023_DongDucDung"
PROGRAM = (
    "main.py", "config.py", "data_io.py", "preparation.py", "features.py", "prefixspan.py",
    "models.py", "evaluation.py", "artifacts.py", "run.cmd", "README.md", "requirements.txt",
    "config.json", "config.appliances.json", "fetch_data.py", "make_fixture.py", "smoke_weka.py",
    "build_report.py",
    "revision_data.py", "revision_features.py", "revision_experiment.py", "revision_weka.py",
    "revision_diagnostics.py", "revision_model.py", "revision_report.py",
    "assemble_delivery.py", "bootstrap_wheels.py", "check_clean_install.py", "verify_submission.py",
    "study_data.py", "study_features.py", "study_experiment.py", "study_weka.py",
    "study_transfer.py", "study_figures.py", "study_model.py", "study_report.py", "study_merge.py",
    "run.sh", "study_complaints.py", "study_v3.py", "study_v3_transfer.py", "study_v3_summary.py", "study_minilm.py",
    "study_v3_external.py",
    "study_v4.py", "study_v5.py", "study_v5_checks.py", "study_v5_replay.py", "study_v5_report.py",
    "study_v5_review.py", "study_v5_report_support.py",
)
REVIEW_RUNS = ("study_v5_review", "study_v5_minilm_review", "study_v5_posix", "study_v5_report_evidence")
REFERENCE_RUNS = (
    "experiment_01", "fixture-full", "fixture-smoke", "revision_cv", "revision_weka",
    "revision_calendar", "revision_diagnostics", "study_cv", "study_weka", "study_transfer",
    "study_figures", "study_v3", "study_v3_weka", "study_v3_transfer", "study_v3_minilm",
    "study_v3_external",
)


def verify_v4_release(code):
    from study_v4 import require_hashes, verify_evidence

    verify_evidence(code, code / "runs/study_v4")
    bundles = code / "models_text"
    meta = read_json(bundles / "metadata.json")
    if meta["recommended"] != "log_text":
        raise ValueError("Unexpected active model in the v4 package")
    require_hashes(bundles, meta["checksums"], ("CATBOOST_TEXT.cbm", "LOGISTIC_TEXT.joblib", "REVIEW_TEXT_STACK.joblib"))
    weka = code / "runs/study_v3_weka"
    manifest = read_json(weka / "manifest.json")
    for key, filename in (("step2_artifact", "DECISIONTREE.model"), ("logistic_artifact", "WEKA_LOGISTIC.model")):
        model = manifest[key]
        if model["file"] != filename or sha256_file(weka / filename) != model["sha256"]:
            raise ValueError(f"Weka model checksum mismatch: {filename}")


def verify_v5_release(code):
    from threadpoolctl import threadpool_limits
    from study_v5 import verify_evidence
    from study_v5_checks import SETTINGS, verify_checks
    from study_v5_replay import verify_replay
    from study_v5_review import verify_review
    from study_v5_report_support import verify_report_evidence

    with threadpool_limits(limits=2):
        verify_evidence(code, code / "runs/study_v5")
        for name in SETTINGS:
            verify_checks(code, code / "runs" / f"study_v5_{name}", name)
        verify_replay(code, code / "runs/study_v5_replay/verification.json")
        verify_review(code, code / "runs/study_v5_review", "review")
        verify_review(code, code / "runs/study_v5_minilm_review", "minilm")
        verify_report_evidence(code)
        posix = code / "runs/study_v5_posix/verification.json"
        if posix.is_file():
            verify_replay(code, posix)


def complete_cv_inputs(code):
    """Export the product and sequence inputs for every saved outer fold."""
    import numpy as np
    from data_io import read_products, write_products
    from evaluation import load_folds, table_for
    from features import BASE_FEATURE_NAMES, extend_matrix, feature_names, write_arff
    from prefixspan import validate_patterns

    run = code / "runs/experiment_01"
    samples = read_products(code / "data/prepared/products.csv.gz")
    table = table_for(samples)
    folds = load_folds(run / "folds.csv", samples)
    assignment = np.fromiter((folds[pid] for pid in table.ids), dtype=int, count=len(samples))
    for fold in range(1, 11):
        directory = run / f"fold_{fold:02}"
        patterns = read_json(directory / "patterns.json")
        validate_patterns(patterns)
        fit = np.flatnonzero(assignment != fold)
        test = np.flatnonzero(assignment == fold)
        if patterns["n_train"] != len(fit):
            raise ValueError(f"PrefixSpan training size differs in fold {fold}")
        with TemporaryDirectory(dir=directory) as temporary:
            stage = Path(temporary)
            for split, indices in (("train", fit), ("test", test)):
                part = table.select(indices)
                base = stage / f"{split}_base.arff"
                write_arff(base, BASE_FEATURE_NAMES, part.base, part.y)
                if sha256_file(base) != sha256_file(directory / base.name):
                    raise ValueError(f"Saved ARFF rows differ from the fold manifest: {directory.name}/{base.name}")
                sequence = stage / f"{split}_sequence.arff"
                write_arff(sequence, feature_names(patterns),
                           extend_matrix(part.base, part.sequences, patterns), part.y)
                products = stage / f"{split}_products.csv.gz"
                write_products(products, (samples[i] for i in indices))
                for path in (sequence, products):
                    target = directory / path.name
                    if target.exists():
                        if sha256_file(path) != sha256_file(target):
                            raise ValueError(f"Saved fold input differs from its reconstruction: {target}")
                    else:
                        path.rename(target)


def assemble(report, target, study_v4=False, study_v5=False):
    study_v4 = study_v4 or study_v5
    text = "\n".join(page.extract_text() for page in PdfReader(report).pages)
    for phrase in ("ITCSIU24045", "ITCSIU24090", "ITCSIU24023", "Model Evaluation"):
        if phrase.casefold() not in text.casefold():
            raise ValueError(f"Report is missing required text: {phrase}")
    if study_v4 and "fixed-vintage" not in text.casefold():
        raise ValueError("The v4 package requires the fixed-vintage report section")
    if study_v5 and "annual out-of-time protocol" not in text.casefold():
        raise ValueError("The v5 package requires the annual out-of-time report section")
    if study_v5:
        for phrase in ("Introduction", "Data Pre-Processing", "Classification/Prediction Algorithm",
                       "Improvement of Results", "Conclusions", "References", "PrefixSpan"):
            if phrase.casefold() not in text.casefold():
                raise ValueError(f"Report is missing required content: {phrase}")
    verification = read_json(ROOT / "runs" / "verification.json")
    clean = read_json(ROOT / "runs" / "clean_install.json")
    if verification["status"] != "passed" or set(verification["relocated_model_ids"]) != set(REGISTRY):
        raise ValueError("Submission verification is incomplete")
    if clean["status"] != "passed" or set(clean["clean_install_model_ids"]) != set(REGISTRY):
        raise ValueError("Clean installation verification is incomplete")
    with staged_output(target) as stage:
        shutil.copy2(report, stage / "report.pdf")
        code = stage / "code"
        code.mkdir()
        for name in PROGRAM:
            shutil.copy2(ROOT / name, code / name)
        shutil.copytree(ROOT / "tests", code / "tests", ignore=shutil.ignore_patterns("__pycache__"))
        (code / "data").mkdir()
        shutil.copy2(ROOT / "data" / "demo_history.json", code / "data" / "demo_history.json")
        shutil.copytree(ROOT / "data" / "prepared", code / "data" / "prepared")
        shutil.copytree(ROOT / "data" / "fixtures", code / "data" / "fixtures")
        shutil.copytree(ROOT / "models", code / "models")
        (code / "runs").mkdir()
        for name in REFERENCE_RUNS:
            source = ROOT / "runs" / name
            if source.is_dir():
                shutil.copytree(source, code / "runs" / name)
        if study_v4:
            shutil.copytree(ROOT / "runs" / "study_v4", code / "runs" / "study_v4")
        if study_v5:
            from study_v5_checks import SETTINGS

            for name in ("study_v5", "study_v5_replay", *(f"study_v5_{name}" for name in SETTINGS), *REVIEW_RUNS):
                if name == "study_v5_posix" and not (ROOT / "runs" / name).is_dir():
                    continue
                shutil.copytree(ROOT / "runs" / name, code / "runs" / name)
        if (ROOT / "models_revised").is_dir():
            shutil.copytree(ROOT / "models_revised", code / "models_revised")
            shutil.copy2(ROOT / "data/revision_demo.json", code / "data/revision_demo.json")
        if (ROOT / "models_weka").is_dir():
            shutil.copytree(ROOT / "models_weka", code / "models_weka")
        if (ROOT / "models_text").is_dir():
            shutil.copytree(ROOT / "models_text", code / "models_text")
            shutil.copy2(ROOT / "data/demo_text_history.json", code / "data/demo_text_history.json")
        shutil.copy2(ROOT / "runs" / "verification.json", code / "runs" / "verification.json")
        shutil.copy2(ROOT / "runs" / "clean_install.json", code / "runs" / "clean_install.json")
        for path in (stage / "report.pdf", code / "data" / "prepared" / "products.csv.gz",
                     *(code / "models" / spec.filename for spec in REGISTRY.values())):
            source = report if path.name == "report.pdf" else ROOT / path.relative_to(code)
            if sha256_file(source) != sha256_file(path):
                raise RuntimeError(f"Copied artifact failed checksum: {path.name}")
        if study_v4:
            verify_v4_release(code)
        if study_v5:
            complete_cv_inputs(code)
            verify_v5_release(code)


def submission_zip(folder, destination):
    from fetch_data import verify as verify_reviews
    from study_data import META_SHA256
    from study_v3_external import GIFT_CARDS_SHA256, gift_cards_source

    raw = ROOT / "data/raw"
    reviews, metadata, transfer = raw / "Appliances.jsonl", raw / "meta_Appliances.jsonl.gz", gift_cards_source(ROOT)
    verify_reviews(reviews)
    for path, expected in ((metadata, META_SHA256), (transfer, GIFT_CARDS_SHA256)):
        if sha256_file(path) != expected:
            raise ValueError(f"Dataset checksum mismatch: {path.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / destination.name
        with ZipFile(stage, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    archive.write(path, Path(GROUP) / path.relative_to(folder))
            for path in (reviews, metadata, transfer):
                compression = ZIP_STORED if path.suffix == ".gz" else ZIP_DEFLATED
                archive.write(path, Path(GROUP) / "code/data/raw" / path.name, compress_type=compression)
        with ZipFile(stage) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f"ZIP integrity check failed: {bad}")
        stage.replace(destination)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, default=ROOT.parent / "report.pdf")
    cli.add_argument("--out", type=Path, default=ROOT.parent / GROUP)
    cli.add_argument("--study-v4", action="store_true", help="require and verify current v4 evidence")
    cli.add_argument("--study-v5", action="store_true", help="require the annual replay and calibrated bundle")
    cli.add_argument("--zip", type=Path, help="also create the named submission ZIP with the pinned raw datasets")
    inputs = cli.parse_args()
    folder = inputs.out.resolve()
    if inputs.zip and (inputs.zip.resolve().exists() or inputs.zip.resolve().is_relative_to(folder)):
        cli.error("--zip needs a new path outside the submission folder")
    assemble(inputs.report.resolve(), folder, inputs.study_v4, inputs.study_v5 or bool(inputs.zip))
    if inputs.zip:
        submission_zip(folder, inputs.zip.resolve())
    print(f"Published submission folder: {inputs.out}")
