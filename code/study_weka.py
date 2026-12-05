"""Nested Weka screening and deterministic score-tie sensitivity."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from config import load_config
from data_io import read_history, read_json, read_products, staged_output, write_json, sha256_file
from evaluation import environment
from features import BASE_FEATURE_NAMES, history_matrix, make_matrix, write_arff
from models import REGISTRY, _equal_headers, read_arff, runtime, score_history, score_risk, save_model, load_model
from revision_experiment import ROOT, csv_out, read_rows
from revision_weka import WEKA

CANDIDATES = {
    "j48_20": ("trees.J48", ["-C", ".1", "-M", "20", "-A"]),
    "j48_60": ("trees.J48", ["-C", ".2", "-M", "60", "-A"]),
    "rf_depth6": ("trees.RandomForest", ["-I", "150", "-depth", "6", "-M", "20", "-num-slots", "2"]),
    "rf_depth9": ("trees.RandomForest", ["-I", "200", "-depth", "9", "-M", "25", "-num-slots", "2"]),
    "logistic_ridge": ("functions.Logistic", ["-R", ".1"]),
    "simple_logistic": ("functions.SimpleLogistic", ["-I", "30"]),
    "bagging": ("meta.Bagging", ["-I", "80", "-num-slots", "2", "-W", "weka.classifiers.trees.REPTree", "--", "-M", "20"]),
    "bagging_j48": ("meta.Bagging", ["-I", "40", "-num-slots", "2", "-W", "weka.classifiers.trees.J48", "--", "-C", ".1", "-M", "20", "-A"]),
    "adaboost_120": ("meta.AdaBoostM1", ["-I", "120"]),
    "logitboost_100": ("meta.LogitBoost", ["-I", "100", "-H", ".1"]),
    "logistic": WEKA["logistic"],
}
SPEC = REGISTRY["j48"]
INNER_CANDIDATES = ("j48_20", "j48_60", "logistic_ridge", "simple_logistic", "logistic")
OUTER_CANDIDATES = (*INNER_CANDIDATES, "rf_depth6", "bagging_j48")


def subset(data, ids):
    from weka.core.dataset import Instances

    result = Instances.template_instances(data, capacity=len(ids))
    for i in ids:
        result.add_instance(data.get_instance(int(i)))
    return result


def fit(name, train):
    from weka.classifiers import Classifier

    family, options = CANDIDATES[name]
    model = Classifier(classname=f"weka.classifiers.{family}", options=options)
    model.build_classifier(train)
    return model


def tie_bounds(y, p):
    n = len(y)
    bounds = []
    for ordering in (y, -y):
        ranked = y[np.lexsort((ordering, -p))]
        precision = np.cumsum(ranked) / np.arange(1, n + 1)
        bounds.append(float((precision * ranked).sum() / y.sum()))
    return bounds


def run(reference, config, out, products, only_fold=None, study_v3=False):
    archived = tuple(name for name in CANDIDATES if name != "bagging_j48")
    inner_candidates = INNER_CANDIDATES if study_v3 else archived
    outer_candidates = OUTER_CANDIDATES if study_v3 else archived
    inner_folds = 3 if study_v3 else 2
    old = defaultdict(list)
    for row in read_rows(reference / "predictions.csv"):
        if row["model"] == "j48":
            old[int(row["fold_id"])].append(row)
    search, metrics, selected_rows = [], [], []
    with staged_output(out) as stage, runtime([SPEC], config):
        for fold in [only_fold] if only_fold else range(1, 11):
            part = reference / f"fold_{fold:02}"
            train, y_train = read_arff(part / "train_base.arff", labels_required=True)
            test, y = read_arff(part / "test_base.arff", labels_required=True)
            y, y_train = np.array(y), np.array(y_train)
            internal = []
            for a, b in StratifiedKFold(inner_folds, shuffle=True, random_state=42 + fold).split(y_train, y_train):
                internal.append((subset(train, a), subset(train, b), y_train[b]))
            inner = {}
            for name in inner_candidates:
                values = [average_precision_score(truth, score_risk(SPEC, fit(name, left), right, config))
                          for left, right, truth in internal]
                inner[name] = float(np.mean(values))
                search.append({"fold": fold, "candidate": name, "inner_ap": inner[name]})
            best = max(inner, key=inner.get)
            tree = max(("j48_20", "j48_60"), key=inner.get)
            selected_rows.append({"fold": fold, "best": best, "tree": tree, "best_inner_ap": inner[best]})
            for name in outer_candidates:
                begin = perf_counter()
                model = fit(name, train)
                fit_ms = (perf_counter() - begin) * 1000
                begin = perf_counter()
                p = score_risk(SPEC, model, test, config)
                elapsed = (perf_counter() - begin) * 1000
                for label in (name, *(["selected"] if name == best else []), *(["step2_j48"] if name == tree else [])):
                    metrics.append({"fold": fold, "model": label, "ap": average_precision_score(y, p),
                                    "roc_auc": roc_auc_score(y, p), "f1_risk": f1_score(y, p >= .5),
                                    "accuracy": float((y == (p >= .5)).mean()), "fit_ms": fit_ms, "score_ms": elapsed})
            reference_p = np.array([float(row["p_risk"]) for row in old[fold]])
            np.testing.assert_array_equal(y, [int(row["y_true"]) for row in old[fold]])
            lower, upper = tie_bounds(y, reference_p)
            selected_rows[-1].update(j48_unique_scores=len(np.unique(reference_p)),
                                     j48_tie_pessimistic_ap=lower, j48_tie_optimistic_ap=upper,
                                     j48_grouped_ap=average_precision_score(y, reference_p))
            print(f"Nested Weka fold {fold:02}: {best}, tree {tree}", flush=True)
        csv_out(stage / "inner.csv", search)
        csv_out(stage / "selection.csv", selected_rows)
        csv_out(stage / "metrics.csv", metrics)
        document = {"environment": environment([SPEC]), "complete": only_fold is None, "inner_folds": inner_folds,
                    "folds_sha256": sha256_file(reference / "folds.csv"),
                    "options": {name: CANDIDATES[name] for name in outer_candidates},
                    "inner_candidates": inner_candidates, "outer_candidates": outer_candidates}
        if only_fold is None:
            samples = read_products(products)
            y_all = [int(sample.label == "RISK") for sample in samples]
            chosen = max(("j48_20", "j48_60"), key=lambda n: np.mean(
                [row["inner_ap"] for row in search if row["candidate"] == n]))
            with TemporaryDirectory() as temp:
                arff = Path(temp) / "all.arff"
                write_arff(arff, BASE_FEATURE_NAMES, make_matrix(s.history for s in samples), y_all)
                dataset, _ = read_arff(arff, labels_required=True)
                model = fit(chosen, dataset)
                target = stage / "DECISIONTREE.model"
                save_model(SPEC, model, target, dataset)
                restored, header = load_model(SPEC, target, config)
                _equal_headers(dataset, header)
                demo = subset(dataset, range(5))
                scores = score_risk(SPEC, model, demo, config)
                np.testing.assert_allclose(scores, score_risk(SPEC, restored, demo, config))
                document["step2_artifact"] = {"candidate": chosen, "file": target.name, "sha256": sha256_file(target),
                                             "demo_scores": scores.tolist()}
                tree = str(model)
                rules = [line for line in tree.splitlines() if (" <= " in line or " > " in line)]
                document["tree"] = {"leaves": sum(":" in rule for rule in rules),
                                    "depth": max((line.count("|   ") + 1 for line in rules), default=0),
                                    "first_rules": rules[:5]}
                (stage / "decision_tree.txt").write_text(tree, encoding="utf-8")
                if study_v3:
                    logistic_model = fit("simple_logistic", dataset)
                    logistic_path = stage / "WEKA_LOGISTIC.model"
                    save_model(SPEC, logistic_model, logistic_path, dataset)
                    restored, header = load_model(SPEC, logistic_path, config)
                    _equal_headers(dataset, header)
                    logistic_scores = score_risk(SPEC, logistic_model, demo, config)
                    np.testing.assert_allclose(logistic_scores, score_risk(SPEC, restored, demo, config))
                    document["logistic_artifact"] = {"candidate": "simple_logistic", "file": logistic_path.name,
                                                     "sha256": sha256_file(logistic_path), "demo_scores": logistic_scores.tolist()}
        write_json(stage / "manifest.json", document)


def predict(bundle, input_path, config, model="tree"):
    artifact = read_json(bundle / "manifest.json")["step2_artifact" if model == "tree" else "logistic_artifact"]
    binary = bundle / artifact["file"]
    if sha256_file(binary) != artifact["sha256"]:
        raise ValueError("Decision tree checksum mismatch")
    pid, history = read_history(input_path)
    with runtime([SPEC], config):
        model, header = load_model(SPEC, binary, config)
        p = float(score_history(SPEC, model, header, history_matrix(history), config))
    threshold = config["risk_threshold"]
    return {"parent_asin": pid, "model": artifact["candidate"], "p_risk": p, "threshold": threshold,
            "predicted_label": "RISK" if p >= threshold else "NORMAL"}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference", type=Path, default=ROOT / "runs/experiment_01")
    cli.add_argument("--config", type=Path, default=ROOT / "config.appliances.json")
    cli.add_argument("--products", type=Path, default=ROOT / "data/prepared/products.csv.gz")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--predict", type=Path, metavar="HISTORY_JSON")
    cli.add_argument("--bundle", type=Path, default=ROOT / "runs/study_weka")
    cli.add_argument("--model", choices=("tree", "logistic"), default="tree")
    cli.add_argument("--study-v3", action="store_true", help="use the focused three-inner-fold study and export SimpleLogistic")
    cli.add_argument("--fold", type=int, choices=range(1, 11))
    args = cli.parse_args()
    config = load_config(args.config)
    if args.predict:
        print(json.dumps(predict(args.bundle, args.predict, config, args.model)))
    else:
        run(args.reference, config, args.out.resolve(), args.products, args.fold, args.study_v3)
