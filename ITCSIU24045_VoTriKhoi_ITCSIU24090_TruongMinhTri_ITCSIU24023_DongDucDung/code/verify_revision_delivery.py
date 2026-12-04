"""Verify lightweight submission ZIP from an extracted directory and a fresh Python environment."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from assemble_delivery import GROUP, ROOT, assemble
from check_clean_install import run
from data_io import write_json


def zip_submission(group, target):
    if target.suffix.lower() != ".zip" or target.exists():
        raise ValueError("Choose a new .zip output path")
    shutil.make_archive(str(target.with_suffix("")), "zip", root_dir=group.parent, base_dir=group.name)


def verify(archive, output, wheels):
    with TemporaryDirectory(prefix="dm verification ") as temp:
        extracted = Path(temp)
        shutil.unpack_archive(archive, extracted, "zip")
        code = extracted / GROUP / "code"
        env = extracted / "venv"
        run(code, [sys.executable, "-m", "venv", env])
        python = env / "Scripts/python.exe"
        run(code, [python, "-m", "pip", "install", "--no-cache-dir", "--no-index", "--find-links",
                   wheels, "--only-binary=:all:", "-r", "requirements.txt"])
        dependency_check = run(code, [python, "-m", "pip", "check"]).strip()
        tests = subprocess.run([str(python), "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
                               cwd=code, check=True, capture_output=True, text=True).stderr
        smoke = run(code, [python, "-B", "smoke_weka.py"]).strip()
        demo = {}
        references = json.loads((code / "models/model_verify.json").read_text(encoding="utf-8"))
        for name in dict.fromkeys(row["model"] for row in references):
            checked = next(row for row in references if row["model"] == name)
            history = extracted / "test input.json"
            write_json(history, checked["input"])
            result = json.loads(run(code, [python, "-B", "main.py", "predict", "--model", name,
                                          "--model-dir", "models", "--input", history]))
            if abs(result["p_risk"] - checked["p_risk_after_load"]) > 1e-7 or result["predicted_label"] != checked["predicted_label"]:
                raise RuntimeError(f"Reloaded model disagrees with archived score: {name}")
            demo[name] = result
        if (code / "models_revised").is_dir():
            demo["cat_full"] = json.loads(run(code, [python, "-B", "revision_model.py", "predict",
                                                     "--bundle", "models_revised", "--input", "data/revision_demo.json"]))
        fold = Path("runs/experiment_01/fold_01")
        checks = {}
        for mode, suffix, stem in (("arff", ".arff", "base"), ("products", ".csv.gz", "products")):
            train = fold / f"train_{stem}{suffix}"
            test = fold / f"test_{stem}{suffix}"
            for style, parent in (("relative", Path(".")), ("absolute", code)):
                run(code, [python, "-B", "main.py", "evaluate-split", "--input-format", mode,
                           "--train", parent / train, "--test", parent / test, "--config", "config.appliances.json",
                           "--out", extracted / f"{mode}_{style}"])
            ref, alt = [(extracted / f"{mode}_{style}/predictions.csv").read_bytes()
                        for style in ("relative", "absolute")]
            if ref != alt:
                raise RuntimeError(f"Relative and absolute predictions differ: {mode}")
            checks[mode] = {"rows": len(ref.splitlines()) - 1, "identical": True}
        version = run(code, [python, "-V"]).strip().removeprefix("Python ")
        java = json.loads((code / "runs/revision_weka/run_info.json").read_text(encoding="utf-8"))["environment"]["java"]
        write_json(output, {"status": "passed", "python": version, "java": java, "fresh_windows_venv": True,
                            "pip_check": dependency_check, "unit_tests": tests.splitlines()[-3:],
                            "weka_smoke": smoke, "prediction_samples": demo, "path_checks": checks})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, default=ROOT.parent / "report.pdf")
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--verification", type=Path, required=True)
    cli.add_argument("--wheels", type=Path, default=ROOT / ".downloads")
    args = cli.parse_args()
    with TemporaryDirectory(prefix="Build revision ZIP ") as temp:
        group = Path(temp) / GROUP
        assemble(args.report.resolve(), group)
        zip_submission(group, args.archive.resolve())
    verify(args.archive.resolve(), args.verification.resolve(), args.wheels.resolve())
