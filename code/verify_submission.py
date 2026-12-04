"""Exercise independent paths, result provenance and relocated model binaries."""
import argparse
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from data_io import read_csv, read_json, sha256_file, write_json
from evaluation import METRIC_FIELDS, PRED_FIELDS
from models import REGISTRY

ROOT = Path(__file__).resolve().parent


def _present(path):
    if not path.is_file():
        raise RuntimeError(f"Missing required artifact: {path}")


def _run(cwd, *args, expected=0):
    launcher = Path(os.path.relpath(ROOT / "run.cmd", cwd))
    result = subprocess.run([str(launcher), *map(str, args)], cwd=cwd, capture_output=True,
                            text=True, encoding="utf-8", errors="replace",
                            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"},
                            timeout=1200)
    if result.returncode != expected:
        raise RuntimeError(f"{args}: code {result.returncode}, expected {expected}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def _same_predictions(a, b):
    if len(a) != len(b):
        raise RuntimeError("Prediction row counts differ")
    for row, other in zip(a, b, strict=True):
        if row["y_pred"] != other["y_pred"] or row["y_true"] != other["y_true"]:
            raise RuntimeError("Predicted or true label changed across paths")
        if not math.isclose(float(row["p_risk"]), float(other["p_risk"]), rel_tol=1e-6, abs_tol=1e-7):
            raise RuntimeError("Risk score changed across equivalent inputs")


def _pred(path):
    return [row for _, row in read_csv(path, PRED_FIELDS)]


def verify(run, products, models, result_file):
    info = read_json(run / "run_info.json")
    metadata = read_json(models / "model_metadata.json")
    if set(info["models"]) != set(REGISTRY) or not info["complete_cv"]:
        raise RuntimeError("Primary CV is incomplete")
    if sha256_file(products) != info["products_sha256"] or metadata["products_sha256"] != info["products_sha256"]:
        raise RuntimeError("Mismatched product dataset")
    if metadata["evaluation_run_sha256"] != sha256_file(run / "run_info.json"):
        raise RuntimeError("Binaries do not come from the primary evaluation run")
    for name, digest in info["result_sha256"].items():
        if sha256_file(run / name) != digest:
            raise RuntimeError(f"Changed evaluation artifact: {name}")
    metric_count = sum(1 for _ in read_csv(run / "metrics_by_fold.csv", METRIC_FIELDS))
    primary_preds = _pred(run / "predictions.csv")
    if metric_count != 50 or len(primary_preds) != 5 * info["n_products"]:
        raise RuntimeError("Primary CV row count is wrong")
    fixture_profile = read_json(ROOT / "data" / "fixtures" / "prepared" / "data_profile.json")
    assert [fixture_profile[key] for key in ("raw_rows", "clean_reviews", "products_used", "risk_count")] == [347, 345, 20, 10]
    fixture = ROOT / "runs" / "fixture-full"
    assert len(_pred(fixture / "predictions.csv")) == 100
    assert sum(1 for _ in read_csv(fixture / "metrics_by_fold.csv", METRIC_FIELDS)) == 50
    comparisons = {}
    with TemporaryDirectory(prefix="Review verification ", dir=ROOT.parent) as temporary:
        stage = Path(temporary)
        outside = stage / "Independent input files"
        outside.mkdir()
        for name in ("train_products.csv.gz", "test_products.csv.gz", "train_base.arff", "test_base.arff"):
            shutil.copy2(run / "fold_01" / name, outside / name)
        config = ROOT / "config.appliances.json"
        a, b = outside / "train_products.csv.gz", outside / "test_products.csv.gz"
        _run(stage, "evaluate-split", "--train", a.relative_to(stage), "--test", b.relative_to(stage),
             "--config", config, "--out", "relative result")
        _run(stage, "evaluate-split", "--train", a.resolve(), "--test", b.resolve(),
             "--config", config, "--out", "absolute result")
        left = _pred(stage / "relative result" / "predictions.csv")
        right = _pred(stage / "absolute result" / "predictions.csv")
        expected = [row for row in primary_preds if row["fold_id"] == "1"]
        for result in (left, right):
            if [(row["parent_asin"], row["model"]) for row in result] != [(row["parent_asin"], row["model"]) for row in expected]:
                raise RuntimeError("Product order changed across relative/absolute input paths")
            _same_predictions(result, expected)
        for field in ("train_sha256", "test_sha256"):
            if read_json(stage / "relative result" / "run_info.json")[field] != read_json(stage / "absolute result" / "run_info.json")[field]:
                raise RuntimeError("Split artifact hashes differ by path style")
        comparisons["products_rows_per_run"] = len(left)
        for style in ("relative", "absolute"):
            a_arff, b_arff = outside / "train_base.arff", outside / "test_base.arff"
            if style == "relative":
                a_arff, b_arff = a_arff.relative_to(stage), b_arff.relative_to(stage)
            _run(stage, "evaluate-split", "--input-format", "arff", "--train", a_arff, "--test", b_arff,
                 "--out", f"arff {style}")
            arff = _pred(stage / f"arff {style}" / "predictions.csv")
            _same_predictions(arff, [row for row in expected if row["model"] == "j48"])
            comparisons[f"arff_{style}_rows"] = len(arff)
        _run(stage, "evaluate-split", "--train", a, "--test", a, "--out", "invalid result", expected=2)
        if (stage / "invalid result").exists():
            raise RuntimeError("Failed run published a result directory")
        _run(stage, "train", "--products", ROOT / "data" / "fixtures" / "prepared" / "products.csv.gz",
             "--evaluation-run", ROOT / "runs" / "fixture-smoke", "--out", "incomplete", expected=2)
        relocated = stage / "Relocated model files"
        shutil.copytree(models, relocated)
        checks = read_json(relocated / "model_verify.json")
        for spec in REGISTRY.values():
            details = metadata["models"][spec.id]
            _present(relocated / spec.filename)
            if sha256_file(relocated / spec.filename) != details["model_sha256"]:
                raise RuntimeError("Relocated model checksum failed")
            sample = next(item for item in checks if item["model"] == spec.id)
            history = stage / f"history {spec.id}.json"
            write_json(history, sample["input"])
            value = json.loads(_run(stage, "predict", "--model", spec.id, "--model-dir",
                                    relocated.relative_to(stage), "--input", history.relative_to(stage)))
            if value["model"] != spec.id or value["predicted_label"] != sample["predicted_label"]:
                raise RuntimeError("Relocated model class changed")
            if not math.isclose(value["p_risk"], sample["p_risk_before_save"], rel_tol=1e-6, abs_tol=1e-7):
                raise RuntimeError("Relocated model score changed")
        sample_path = stage / "bad history.json"
        write_json(sample_path, {})
        _run(stage, "predict", "--model", "catboost", "--model-dir", relocated, "--input", sample_path, expected=2)
    write_json(result_file, {"status": "passed", "metric_count": metric_count, "prediction_count": len(primary_preds),
                            "comparisons": comparisons, "relocated_model_ids": list(REGISTRY),
                            "report_summary": "Real fold-1 results matched from relative and absolute external paths in both input formats. All five relocated binaries reproduced their saved predictions."})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT / "runs" / "experiment_01")
    cli.add_argument("--products", type=Path, default=ROOT / "data" / "prepared" / "products.csv.gz")
    cli.add_argument("--models", type=Path, default=ROOT / "models")
    cli.add_argument("--out", type=Path, default=ROOT / "runs" / "verification.json")
    arguments = cli.parse_args()
    verify(arguments.run.resolve(), arguments.products.resolve(), arguments.models.resolve(), arguments.out.resolve())
    print(f"Verified delivery: {arguments.out}")
