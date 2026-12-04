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
)


def assemble(report, target):
    text = "\n".join(page.extract_text() for page in PdfReader(report).pages)
    for phrase in ("ITCSIU24045", "ITCSIU24090", "ITCSIU24023", "Submission Checklist", "Model Evaluation"):
        if phrase not in text:
            raise ValueError(f"Report is missing required text: {phrase}")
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
        for name in ("experiment_01", "experiment_tuned", "calendar_2021", "neural_comparison"):
            source = ROOT / "runs" / name
            if source.is_dir():
                shutil.copytree(source, code / "runs" / name)
        if (ROOT / "models_tuned").is_dir():
            shutil.copytree(ROOT / "models_tuned", code / "models_tuned")
        shutil.copy2(ROOT / "runs" / "verification.json", code / "runs" / "verification.json")
        shutil.copy2(ROOT / "runs" / "clean_install.json", code / "runs" / "clean_install.json")
        for path in (stage / "report.pdf", code / "data" / "prepared" / "products.csv.gz",
                     *(code / "models" / spec.filename for spec in REGISTRY.values())):
            source = report if path.name == "report.pdf" else ROOT / path.relative_to(code)
            if sha256_file(source) != sha256_file(path):
                raise RuntimeError(f"Copied artifact failed checksum: {path.name}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, default=ROOT.parent / "report.pdf")
    cli.add_argument("--out", type=Path, default=ROOT.parent / GROUP)
    inputs = cli.parse_args()
    assemble(inputs.report.resolve(), inputs.out.resolve())
    print(f"Published submission folder: {inputs.out}")
