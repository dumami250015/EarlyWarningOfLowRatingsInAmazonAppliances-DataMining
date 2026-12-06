"""Assemble the submission folder. The source corpus and ZIP stay outside it."""
import argparse
import shutil
from pathlib import Path

from pypdf import PdfReader

from data_io import read_json, sha256_file, staged_output
from models import REGISTRY

ROOT = Path(__file__).resolve().parent
GROUP = "ITCSIU24045_VoTriKhoi_ITCSIU24090_TruongMinhTri_ITCSIU24023_DongDucDung"
PROGRAM = (
    "main.py", "config.py", "data_io.py", "preparation.py", "features.py", "prefixspan.py",
    "models.py", "evaluation.py", "artifacts.py", "run.cmd", "README.md", "requirements.txt",
    "config.json", "config.appliances.json", "fetch_data.py", "make_fixture.py", "smoke_weka.py",
    "build_report.py", "calendar_split.py", "neural_extensions.py", "requirements-neural.txt",
    "revision_data.py", "revision_features.py", "revision_experiment.py", "revision_weka.py",
    "revision_legacy_repeat.py", "revision_diagnostics.py", "revision_model.py", "revision_report.py",
    "assemble_delivery.py", "check_clean_install.py", "verify_revision_delivery.py",
    "study_data.py", "study_features.py", "study_experiment.py", "study_weka.py",
    "study_transfer.py", "study_embeddings.py", "study_figures.py", "study_model.py", "study_report.py", "study_merge.py",
    "run.sh", "study_complaints.py", "study_v3.py", "study_v3_transfer.py", "study_v3_summary.py", "study_minilm.py",
    "study_v3_external.py", "study_v3_report.py",
    "study_v4.py",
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


def assemble(report, target, study_v4=False):
    text = "\n".join(page.extract_text() for page in PdfReader(report).pages)
    for phrase in ("ITCSIU24045", "ITCSIU24090", "ITCSIU24023", "Model Evaluation"):
        if phrase.casefold() not in text.casefold():
            raise ValueError(f"Report is missing required text: {phrase}")
    if study_v4 and "fixed-vintage" not in text.casefold():
        raise ValueError("The v4 package requires the fixed-vintage report section")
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
        shutil.copytree(ROOT / "models", code / "models")
        (code / "runs").mkdir()
        for name in ("experiment_01", "experiment_tuned", "calendar_2021", "neural_comparison",
                     "revision_cv", "revision_weka", "revision_calendar", "revision_diagnostics", "revision_legacy",
                     "study_cv", "study_weka", "study_transfer", "study_embeddings", "study_figures",
                     "study_v3", "study_v3_weka", "study_v3_transfer", "study_v3_minilm", "study_v3_external"):
            source = ROOT / "runs" / name
            if source.is_dir():
                shutil.copytree(source, code / "runs" / name)
        if study_v4:
            shutil.copytree(ROOT / "runs" / "study_v4", code / "runs" / "study_v4")
        if (ROOT / "models_tuned").is_dir():
            shutil.copytree(ROOT / "models_tuned", code / "models_tuned")
        if (ROOT / "models_revised").is_dir():
            shutil.copytree(ROOT / "models_revised", code / "models_revised")
            shutil.copy2(ROOT / "data/revision_demo.json", code / "data/revision_demo.json")
        if (ROOT / "models_weka").is_dir():
            shutil.copytree(ROOT / "models_weka", code / "models_weka")
        if (ROOT / "models_text").is_dir():
            shutil.copytree(ROOT / "models_text", code / "models_text")
            shutil.copy2(ROOT / "data/demo_text_history.json", code / "data/demo_text_history.json")
        if (ROOT / "runs/revision_package_verification.json").is_file():
            shutil.copy2(ROOT / "runs/revision_package_verification.json", code / "runs/revision_package_verification.json")
        shutil.copy2(ROOT / "runs" / "verification.json", code / "runs" / "verification.json")
        shutil.copy2(ROOT / "runs" / "clean_install.json", code / "runs" / "clean_install.json")
        for path in (stage / "report.pdf", code / "data" / "prepared" / "products.csv.gz",
                     *(code / "models" / spec.filename for spec in REGISTRY.values())):
            source = report if path.name == "report.pdf" else ROOT / path.relative_to(code)
            if sha256_file(source) != sha256_file(path):
                raise RuntimeError(f"Copied artifact failed checksum: {path.name}")
        if study_v4:
            verify_v4_release(code)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, default=ROOT.parent / "report.pdf")
    cli.add_argument("--out", type=Path, default=ROOT.parent / GROUP)
    cli.add_argument("--study-v4", action="store_true", help="require and verify current v4 evidence")
    inputs = cli.parse_args()
    assemble(inputs.report.resolve(), inputs.out.resolve(), inputs.study_v4)
    print(f"Published submission folder: {inputs.out}")
