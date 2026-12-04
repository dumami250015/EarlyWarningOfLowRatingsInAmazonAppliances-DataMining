"""Verify deliverable code in a clean Python environment at a different path."""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from assemble_delivery import PROGRAM, ROOT
from data_io import read_json, write_json


def run(cwd, argv):
    args = [str(a) for a in argv]
    if args[0].lower().endswith(".cmd"):
        args[0] = str((cwd / args[0]).resolve())
    result = subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=900,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"})
    if result.returncode:
        raise RuntimeError(f"Clean install check failed: {argv}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def verify():
    with TemporaryDirectory(prefix="Independent install ", dir=ROOT.parent) as destination:
        staging = Path(destination)
        code = staging / "code"
        code.mkdir()
        for filename in PROGRAM:
            shutil.copy2(ROOT / filename, code / filename)
        shutil.copytree(ROOT / "tests", code / "tests", ignore=shutil.ignore_patterns("__pycache__"))
        (code / "data").mkdir()
        shutil.copy2(ROOT / "data" / "demo_history.json", code / "data" / "demo_history.json")
        shutil.copytree(ROOT / "models", code / "models")
        shutil.copytree(ROOT / "runs" / "experiment_01" / "fold_01", staging / "Fold test files")
        run(code, [sys.executable, "-m", "venv", ".venv"])
        python = code / ".venv" / "Scripts" / "python.exe"
        run(code, [python, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir", "--no-index",
                   "--only-binary=:all:", "--find-links", ROOT / ".downloads", "-r", "requirements.txt"])
        run(code, [python, "-m", "pip", "check"])
        run(code, [python, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"])
        run(code, [python, "-B", "smoke_weka.py"])
        reference = read_json(code / "models" / "model_verify.json")
        model_ids = []
        for name in dict.fromkeys(item["model"] for item in reference):
            sample = next(item for item in reference if item["model"] == name)
            file = staging / f"history {name}.json"
            write_json(file, sample["input"])
            value = json.loads(run(staging, [r"code\run.cmd", "predict", "--model", name,
                                             "--model-dir", r"code\models", "--input", file.name]))
            if value["predicted_label"] != sample["predicted_label"] or not math.isclose(
                    value["p_risk"], sample["p_risk_before_save"], rel_tol=1e-6, abs_tol=1e-7):
                raise RuntimeError(f"Clean install changed a prediction: {name}")
            model_ids.append(name)
        fold = staging / "Fold test files"
        run(staging, [r"code\run.cmd", "evaluate-split", "--input-format", "arff",
                      "--train", r"Fold test files\train_base.arff", "--test", r"Fold test files\test_base.arff",
                      "--out", "clean relative result"])
        run(staging, [r"code\run.cmd", "evaluate-split", "--input-format", "arff",
                      "--train", fold / "train_base.arff", "--test", fold / "test_base.arff",
                      "--out", "clean absolute result"])
        one = (staging / "clean relative result" / "predictions.csv").read_bytes()
        two = (staging / "clean absolute result" / "predictions.csv").read_bytes()
        if one != two:
            raise RuntimeError("Clean install produced different results by path style")
    write_json(ROOT / "runs" / "clean_install.json", {"status": "passed", "fresh_venv": True,
               "installed_from_locked_local_wheels": True, "test_suite": True,
               "clean_install_model_ids": model_ids, "clean_arff_paths_byte_identical": True})


if __name__ == "__main__":
    verify()
    print("Clean install, five model reloads and both path styles verified.")
