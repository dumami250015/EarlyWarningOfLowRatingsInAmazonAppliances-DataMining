"""Screen Weka classifiers on the original paired ARFF folds."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from config import load_config
from data_io import read_products, sha256_file, staged_output, write_csv, write_json
from evaluation import compute_metrics, environment
from features import BASE_FEATURE_NAMES, make_matrix, write_arff
from models import REGISTRY, _equal_headers, load_model, read_arff, runtime, save_model, score_risk

ROOT = Path(__file__).resolve().parent
WEKA = {
    "j48": ("trees.J48", []),
    "j48_laplace": ("trees.J48", ["-A"]),
    "reptree": ("trees.REPTree", []),
    "random_forest": ("trees.RandomForest", ["-I", "100", "-num-slots", "2", "-S", "42"]),
    "logistic": ("functions.Logistic", []),
    "naive_bayes": ("bayes.NaiveBayes", []),
    "adaboost": ("meta.AdaBoostM1", ["-I", "20"]),
    "logitboost": ("meta.LogitBoost", ["-I", "20"]),
}


def run(reference, config, out, only_fold=None):
    from weka.classifiers import Classifier

    with (reference / "stage_times_by_fold.csv").open(newline="", encoding="utf-8") as stream:
        historical_io = {int(row["fold_id"]): float(row["arff_write_ms"]) for row in csv.DictReader(stream)}
    with (reference / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        expected = {}
        for row in csv.DictReader(stream):
            if row["model"] == "j48":
                expected.setdefault(int(row["fold_id"]), []).append(row)
    scores_by_product, metrics = [], []
    with staged_output(out) as stage, runtime([REGISTRY["j48"]], config):
        env = environment([REGISTRY["j48"]])
        for fold in [only_fold] if only_fold else range(1, 11):
            directory = reference / f"fold_{fold:02}"
            start = perf_counter()
            train, _ = read_arff(directory / "train_base.arff", labels_required=True)
            test, y = read_arff(directory / "test_base.arff", labels_required=True)
            _equal_headers(train, test)
            load_ms = (perf_counter() - start) * 1000
            records = expected[fold]
            np.testing.assert_array_equal(y, [int(row["y_true"]) for row in records])
            for name, (class_path, options) in WEKA.items():
                start = perf_counter()
                model = Classifier(classname=f"weka.classifiers.{class_path}", options=options)
                model.build_classifier(train)
                fit_ms = (perf_counter() - start) * 1000
                start = perf_counter()
                p = score_risk(REGISTRY["j48"], model, test, config)
                predict_ms = (perf_counter() - start) * 1000
                if name == "j48":
                    np.testing.assert_allclose(p, [float(row["p_risk"]) for row in records], atol=1e-12)
                    if fold == 1:
                        tree = str(model)
                        (stage / "j48_fold_01.txt").write_text(tree, encoding="utf-8")
                predicted = p >= .5
                metrics.append({"fold": fold, "model": name, **compute_metrics(y, p, predicted),
                                "f1_risk": f1_score(y, predicted, zero_division=0),
                                "roc_auc": roc_auc_score(y, p), "distinct_scores": len(np.unique(p)),
                                "fit_ms": fit_ms, "predict_ms": predict_ms, "arff_read_ms": load_ms,
                                "archived_arff_write_ms": historical_io[fold],
                                "batch_pipeline_ms": historical_io[fold] + load_ms + fit_ms + predict_ms})
                scores_by_product.extend({"fold": fold, "model": name, "parent_asin": row["parent_asin"],
                                          "y": int(label), "score": float(score)}
                                         for row, label, score in zip(records, y, p, strict=True))
            print(f"Weka screening fold {fold:02}", flush=True)
        write_csv(stage / "metrics.csv", tuple(metrics[0]), metrics)
        write_csv(stage / "predictions.csv", tuple(scores_by_product[0]), scores_by_product)
        summary = []
        for name in WEKA:
            rows = [row for row in metrics if row["model"] == name]
            summary.append({"model": name, **{
                key: float(np.mean([row[key] for row in rows]))
                for key in ("ap_risk", "accuracy", "precision_risk", "recall_risk", "f1_risk", "roc_auc",
                            "distinct_scores", "fit_ms", "predict_ms", "batch_pipeline_ms")
            }})
        write_csv(stage / "summary.csv", tuple(summary[0]), summary)
        write_json(stage / "run_info.json", {"environment": env, "weka_options": WEKA,
                                            "folds_sha256": sha256_file(reference / "folds.csv"),
                                            "complete": only_fold is None})


def export_best(screen, products, config, out):
    from tempfile import TemporaryDirectory

    from weka.classifiers import Classifier

    from data_io import read_json

    if not read_json(screen / "run_info.json")["complete"]:
        raise ValueError("A complete screening run is required")
    with (screen / "summary.csv").open(encoding="utf-8", newline="") as stream:
        winner = max(csv.DictReader(stream), key=lambda row: float(row["ap_risk"]))
    name = winner["model"]
    class_path, options = WEKA[name]
    samples = read_products(products)
    base = make_matrix(sample.history for sample in samples)
    truth = [int(sample.label == "RISK") for sample in samples]
    spec = REGISTRY["j48"]
    with staged_output(out) as stage, TemporaryDirectory(dir=stage.parent) as temp, runtime([spec], config):
        arff = Path(temp) / "train.arff"
        check = Path(temp) / "verification.arff"
        write_arff(arff, BASE_FEATURE_NAMES, base, truth)
        write_arff(check, BASE_FEATURE_NAMES, base[:5], truth[:5])
        train, _ = read_arff(arff, labels_required=True)
        test, _ = read_arff(check, labels_required=True)
        estimator = Classifier(classname=f"weka.classifiers.{class_path}", options=options)
        estimator.build_classifier(train)
        saved = stage / f"WEKA_{name.upper()}.model"
        save_model(spec, estimator, saved, train)
        restored, header = load_model(spec, saved, config)
        _equal_headers(header, test)
        p = score_risk(spec, estimator, test, config)
        np.testing.assert_allclose(p, score_risk(spec, restored, test, config), atol=1e-12)
        write_json(stage / "metadata.json", {"selection": "descriptive Weka screening", "method": name,
                                              "inner_selection_performed": False, "file": saved.name,
                                              "sha256": sha256_file(saved),
                                              "prediction_check": dict(zip((s.parent_asin for s in samples[:5]), p.tolist()))})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference", type=Path, default=ROOT / "runs/experiment_01")
    cli.add_argument("--config", type=Path, default=ROOT / "config.appliances.json")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--fold", type=int, choices=range(1, 11))
    cli.add_argument("--export-best", type=Path, metavar="SCREEN_DIRECTORY")
    cli.add_argument("--products", type=Path, default=ROOT / "data/prepared/products.csv.gz")
    args = cli.parse_args()
    config = load_config(args.config)
    if args.export_best:
        export_best(args.export_best, args.products, config, args.out.resolve())
    else:
        run(args.reference.resolve(), config, args.out.resolve(), args.fold)
