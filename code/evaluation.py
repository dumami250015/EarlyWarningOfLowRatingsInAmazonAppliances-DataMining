import importlib.metadata
import platform
import sqlite3
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from statistics import mean, stdev
from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

from config import config_fingerprint
from data_io import LABELS, SCHEMA, product_digest, read_csv, read_products, sha256_file, write_csv, write_json, write_products
from features import BASE_FEATURE_NAMES, extend_matrix, feature_names, make_matrix, write_arff
from models import REGISTRY, _equal_headers, fit_model, read_arff, runtime, score_risk
from prefixspan import encode_ratings, mine_patterns

FOLD_FIELDS = ("parent_asin", "fold_id", "label")
PRED_FIELDS = ("fold_id", "parent_asin", "model", "y_true", "y_pred", "p_risk")
SCORES = ("accuracy", "ap_risk", "risk_prevalence", "macro_f1", "precision_risk", "recall_risk")
COUNTS = ("tn", "fp", "fn", "tp")
TIMINGS = ("fit_ms", "predict_ms", "predict_ms_per_product", "sequence_plus_predict_ms_per_product")
METRIC_FIELDS = ("fold_id", "model", "n_train", "n_test", "n_positive_test", "n_features", "n_patterns") + SCORES + COUNTS + TIMINGS
STAGE_FIELDS = ("fold_id", "arff_write_ms", "arff_load_ms", "mine_ms", "transform_train_ms", "transform_test_ms")
DELTA_FIELDS = ("comparison", "fold_id", "metric", "reference_model", "candidate_model", "delta")
INNER_FIELDS = ("outer_fold", "inner_fold", "family", "candidate", "depth", "learning_rate", "trees", "ap_risk", "fit_ms")
COMPARISONS = (("j48", "catboost"), ("catboost", "xgboost"), ("catboost", "catboost_prefixspan"),
               ("xgboost", "xgboost_prefixspan"), ("catboost_prefixspan", "xgboost_prefixspan"))


@dataclass(frozen=True)
class Table:
    ids: tuple
    base: np.ndarray
    y: np.ndarray
    sequences: tuple

    def select(self, indices):
        return Table(tuple(self.ids[i] for i in indices), self.base[indices], self.y[indices],
                     tuple(self.sequences[i] for i in indices))


def table_for(samples):
    histories = [sample.history for sample in samples]
    return Table(tuple(sample.parent_asin for sample in samples), make_matrix(histories),
                 np.asarray([LABELS.index(sample.label) for sample in samples], dtype=int),
                 tuple(encode_ratings(history.ratings) for history in histories))


def make_folds(samples, config):
    y = [sample.label for sample in samples]
    if min(Counter(y)[label] for label in LABELS) < 10:
        raise ValueError("10-fold CV needs at least 10 products in each class")
    splitter = StratifiedKFold(n_splits=10, shuffle=True, random_state=config["split_seed"])
    return {samples[index].parent_asin: fold
            for fold, (_, test) in enumerate(splitter.split(np.zeros(len(y)), y), 1) for index in test}


def load_folds(path, samples):
    expected = {sample.parent_asin: sample.label for sample in samples}
    found = {}
    labels = defaultdict(set)
    for line, row in read_csv(path, FOLD_FIELDS):
        pid, value, label = (row[key] for key in FOLD_FIELDS)
        if value not in {str(number) for number in range(1, 11)} or pid in found or expected.get(pid) != label:
            raise ValueError(f"{path}:{line}: invalid product, label or fold assignment")
        found[pid] = int(value)
        labels[int(value)].add(label)
    if found.keys() != expected.keys() or any(labels[i] != set(LABELS) for i in range(1, 11)):
        raise ValueError(f"{path}: fold file must cover all products once with both classes per fold")
    return found


def environment(specs):
    packages = ["numpy", "scikit-learn", "matplotlib"]
    families = {spec.family for spec in specs}
    packages.extend(name for name in ("catboost", "xgboost") if name in families)
    value = {"python": platform.python_version(), "platform": platform.platform(),
             "processor": platform.processor(), "sqlite": sqlite3.sqlite_version,
             "packages": {name: importlib.metadata.version(name) for name in packages}}
    if "weka" in families:
        from jpype import JClass
        value["packages"]["python-weka-wrapper3"] = importlib.metadata.version("python-weka-wrapper3")
        value["packages"]["JPype1"] = importlib.metadata.version("JPype1")
        value["java"] = str(JClass("java.lang.System").getProperty("java.version"))
        value["weka"] = str(JClass("weka.core.Version").VERSION)
        from weka.classifiers import Classifier
        value["j48_options"] = list(Classifier(classname="weka.classifiers.trees.J48").options)
    return value


def elapsed(start):
    return (perf_counter() - start) * 1000


def classify_scores(scores, threshold):
    return (np.asarray(scores) >= threshold).astype(int)


def compute_metrics(y_true, p_risk, labels):
    tn, fp, fn, tp = map(int, confusion_matrix(y_true, labels, labels=[0, 1]).ravel())
    if tn + fp + fn + tp != len(y_true):
        raise RuntimeError("Confusion matrix count disagrees with test size")
    return {
        "accuracy": accuracy_score(y_true, labels),
        "ap_risk": average_precision_score(y_true, p_risk) if len(set(y_true)) == 2 else None,
        "risk_prevalence": (fn + tp) / len(y_true),
        "macro_f1": f1_score(y_true, labels, labels=[0, 1], average="macro", zero_division=0),
        "precision_risk": precision_score(y_true, labels, pos_label=1, zero_division=0),
        "recall_risk": recall_score(y_true, labels, pos_label=1, zero_division=0),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def tune_models(train, specs, config, outer_fold):
    families = [family for family in ("catboost", "xgboost") if any(spec.family == family for spec in specs)]
    if not families or min(Counter(train.y)[i] for i in (0, 1)) < 3:
        raise ValueError("Inner search requires a boosting family and 3 products per class")
    splits = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=config["split_seed"]).split(train.base, train.y))
    assignments = {train.ids[index]: fold for fold, (_, val) in enumerate(splits, 1) for index in val}
    selected = deepcopy(config)
    decisions = {"inner_fold_by_product": assignments, "families": {}}
    rows = []
    for family in families:
        spec = REGISTRY[family]
        depth_key, trees_key = ("depth", "iterations") if family == "catboost" else ("max_depth", "n_estimators")
        candidates = []
        for depth in (3, 4, 6):
            for rate, trees in ((0.03, 500), (0.05, 300), (0.1, 150)):
                number = len(candidates) + 1
                candidate = deepcopy(config)
                params = {depth_key: depth, trees_key: trees, "learning_rate": rate}
                candidate[family].update(params)
                fold_scores = []
                for inner_fold, (fit, val) in enumerate(splits, 1):
                    start = perf_counter()
                    model = fit_model(spec, train.base[fit], train.y[fit], candidate)
                    fit_ms = elapsed(start)
                    scores = score_risk(spec, model, train.base[val], candidate)
                    ap = float(average_precision_score(train.y[val], scores))
                    fold_scores.append(ap)
                    rows.append(dict(zip(INNER_FIELDS, (outer_fold, inner_fold, family, number, depth, rate, trees, ap, fit_ms))))
                candidates.append((mean(fold_scores), depth, trees, number, params))
        highest = max(item[0] for item in candidates)
        winner = min((item for item in candidates if highest - item[0] <= 1e-12), key=lambda item: item[1:4])
        selected[family].update(winner[4])
        decisions["families"][family] = {"candidate": winner[3], "inner_ap": winner[0], "parameters": selected[family]}
    return selected, rows, decisions


def _model_results(spec, train_input, test_input, train_y, test, fold_id, n_features, n_patterns, stage, config):
    start = perf_counter()
    fitted = fit_model(spec, train_input, train_y, config)
    fit_ms = elapsed(start)
    start = perf_counter()
    scores = score_risk(spec, fitted, test_input, config)
    predict_ms = elapsed(start)
    classes = classify_scores(scores, config["risk_threshold"])
    n_test = len(test.ids)
    rows = [dict(zip(PRED_FIELDS, (fold_id, pid, spec.id, int(truth), int(label), float(score))))
            for pid, truth, label, score in zip(test.ids, test.y, classes, scores, strict=True)]
    metrics = {
        "fold_id": fold_id, "model": spec.id, "n_train": len(train_y), "n_test": n_test,
        "n_positive_test": int(sum(test.y)), "n_features": n_features, "n_patterns": n_patterns,
        **compute_metrics(test.y, scores, classes), "fit_ms": fit_ms, "predict_ms": predict_ms,
        "predict_ms_per_product": predict_ms / n_test,
        "sequence_plus_predict_ms_per_product": (stage["transform_test_ms"] + predict_ms) / n_test if spec.sequence else None,
    }
    return rows, metrics


def evaluate_partition(train, test, folder, fold, specs, config, export_demo=False, arff_pair=None):
    folder.mkdir()
    stage = dict.fromkeys(STAGE_FIELDS)
    stage["fold_id"] = fold
    base_pair = (folder / "train_base.arff", folder / "test_base.arff")
    use_weka = any(spec.family == "weka" for spec in specs)
    if arff_pair is None and (use_weka or export_demo):
        start = perf_counter()
        write_arff(base_pair[0], BASE_FEATURE_NAMES, train.base, train.y)
        write_arff(base_pair[1], BASE_FEATURE_NAMES, test.base, test.y)
        stage["arff_write_ms"] = elapsed(start)
    if use_weka:
        start = perf_counter()
        if arff_pair is None:
            left, train_truth = read_arff(base_pair[0], labels_required=True)
            right, test_truth = read_arff(base_pair[1], labels_required=True)
            if not np.array_equal(train.y, train_truth) or not np.array_equal(test.y, test_truth):
                raise RuntimeError("Label order changed when writing ARFF")
        else:
            left, right = arff_pair
        _equal_headers(left, right)
        stage["arff_load_ms"] = elapsed(start)

    patterns = None
    if any(spec.sequence for spec in specs):
        start = perf_counter()
        patterns = mine_patterns(train.sequences, **config["prefixspan"])
        stage["mine_ms"] = elapsed(start)
        write_json(folder / "patterns.json", patterns)
        start = perf_counter()
        train_extended = extend_matrix(train.base, train.sequences, patterns)
        stage["transform_train_ms"] = elapsed(start)
        start = perf_counter()
        test_extended = extend_matrix(test.base, test.sequences, patterns)
        stage["transform_test_ms"] = elapsed(start)
        if export_demo:
            start = perf_counter()
            names = feature_names(patterns)
            write_arff(folder / "train_sequence.arff", names, train_extended, train.y)
            write_arff(folder / "test_sequence.arff", names, test_extended, test.y)
            stage["arff_write_ms"] = (stage["arff_write_ms"] or 0) + elapsed(start)

    predictions, metrics = [], []
    for spec in specs:
        if spec.family == "weka":
            x_train, x_test, n_features = left, right, 6
        elif spec.sequence:
            x_train, x_test, n_features = train_extended, test_extended, train_extended.shape[1]
        else:
            x_train, x_test, n_features = train.base, test.base, 6
        rows, info = _model_results(spec, x_train, x_test, train.y, test, fold, n_features, n_features - 6, stage, config)
        predictions.extend(rows)
        metrics.append(info)
    return predictions, metrics, stage


def summarize(metrics, specs):
    result = []
    for spec in specs:
        rows = [row for row in metrics if row["model"] == spec.id]
        item = {"model": spec.id, "folds": len(rows),
                "n_valid_ap_folds": sum(row["ap_risk"] is not None for row in rows)}
        for key in SCORES + TIMINGS:
            values = [row[key] for row in rows if row[key] is not None]
            item[f"{key}_mean"] = mean(values) if values else None
            item[f"{key}_std"] = stdev(values) if len(values) > 1 else None
        item.update({f"{key}_total": sum(row[key] for row in rows) for key in COUNTS})
        result.append(item)
    return result


def deltas(metrics):
    rows = {(row["fold_id"], row["model"]): row for row in metrics}
    for fold in sorted({key[0] for key in rows}):
        for reference, candidate in COMPARISONS:
            if (fold, reference) not in rows or (fold, candidate) not in rows:
                continue
            for metric in SCORES + COUNTS + TIMINGS:
                a, b = rows[(fold, reference)][metric], rows[(fold, candidate)][metric]
                if a is not None and b is not None:
                    yield dict(zip(DELTA_FIELDS, (f"{candidate}-{reference}", fold, metric, reference, candidate, b - a)))


def audit_predictions(path, specs, expected, metrics, threshold):
    groups = defaultdict(list)
    for _, row in read_csv(path, PRED_FIELDS):
        key = int(row["fold_id"]), row["model"]
        truth, label, score = int(row["y_true"]), int(row["y_pred"]), float(row["p_risk"])
        if not 0 <= score <= 1 or label != int(score >= threshold):
            raise RuntimeError("Saved prediction has an invalid score or class")
        groups[key].append((row["parent_asin"], truth, label, score))
    wanted_keys = {(fold, spec.id) for fold in expected for spec in specs}
    if groups.keys() != wanted_keys:
        raise RuntimeError("Saved prediction rows have unexpected folds or model IDs")
    for metric in metrics:
        fold, model = metric["fold_id"], metric["model"]
        ids, truth, labels, scores = zip(*groups[(fold, model)], strict=True)
        if tuple(zip(ids, truth)) != expected[fold]:
            raise RuntimeError(f"Fold {fold}, {model}: saved test sample IDs do not match")
        observed = compute_metrics(truth, scores, labels)
        if any(observed[k] != metric[k] for k in observed):
            raise RuntimeError(f"Fold {fold}, {model}: saved scores do not reconstruct metrics")


def _write_results(out, specs, predictions, metrics, stages, expected, config, info):
    write_csv(out / "predictions.csv", PRED_FIELDS, predictions)
    audit_predictions(out / "predictions.csv", specs, expected, metrics, config["risk_threshold"])
    write_csv(out / "metrics_by_fold.csv", METRIC_FIELDS, metrics)
    write_csv(out / "stage_times_by_fold.csv", STAGE_FIELDS, stages)
    summary = summarize(metrics, specs)
    write_csv(out / "summary.csv", tuple(summary[0]), summary)
    write_csv(out / "paired_deltas.csv", DELTA_FIELDS, deltas(metrics))
    files = ("predictions.csv", "metrics_by_fold.csv", "stage_times_by_fold.csv", "summary.csv", "paired_deltas.csv",
             "folds.csv", "inner_search.csv", "selected_params_by_fold.json")
    info.update({"schema_version": SCHEMA, "models": [spec.id for spec in specs], "folds": list(expected),
                 "config": config, "config_sha256": config_fingerprint(config), "environment": environment(specs),
                 "result_sha256": {name: sha256_file(out / name) for name in files if (out / name).is_file()},
                 "timing_scope": "CPU sequential folds; Weka row inference, boosting batch inference; shared stages separate"})
    write_json(out / "run_info.json", info)
    return summary


def evaluate(products, out, config, specs, *, fold=None, folds_file=None, tune=False):
    digest = product_digest(products, config)
    samples = read_products(products)
    table = table_for(samples)
    assignments = load_folds(folds_file, samples) if folds_file else make_folds(samples, config)
    write_csv(out / "folds.csv", FOLD_FIELDS,
              (dict(zip(FOLD_FIELDS, (sample.parent_asin, assignments[sample.parent_asin], sample.label))) for sample in samples))
    folds = [fold] if fold is not None else list(range(1, 11))
    predictions, metrics, stage_rows, search_rows = [], [], [], []
    expected, selections = {}, {}
    started = perf_counter()
    with runtime(specs, config):
        for number in folds:
            is_test = np.asarray([assignments[pid] == number for pid in table.ids])
            train_index, test_index = np.flatnonzero(~is_test), np.flatnonzero(is_test)
            train, test = table.select(train_index), table.select(test_index)
            if set(train.ids) & set(test.ids) or set(test.y) != {0, 1}:
                raise RuntimeError(f"Invalid test partition at fold {number}")
            expected[number] = tuple(zip(test.ids, map(int, test.y)))
            effective = config
            if tune:
                start = perf_counter()
                effective, inner, selection = tune_models(train, specs, config, number)
                selection["search_ms"] = elapsed(start)
                search_rows.extend(inner)
                selections[str(number)] = selection
            folder = out / f"fold_{number:02}"
            rows, stats, stage = evaluate_partition(train, test, folder, number, specs, effective, export_demo=number == 1)
            if number == 1:
                write_products(folder / "train_products.csv.gz", (samples[j] for j in train_index))
                write_products(folder / "test_products.csv.gz", (samples[j] for j in test_index))
            predictions.extend(rows)
            metrics.extend(stats)
            stage_rows.append(stage)
            print(f"Completed fold {number:02}: {len(train.ids)} train, {len(test.ids)} test", flush=True)
        if len(folds) == 10 and Counter(pid for pairs in expected.values() for pid, _ in pairs) != Counter(table.ids):
            raise RuntimeError("Outer test coverage must include each product exactly once")
        if tune:
            write_csv(out / "inner_search.csv", INNER_FIELDS, search_rows)
            write_json(out / "selected_params_by_fold.json", selections)
        info = {
            "mode": "cv", "complete_cv": len(folds) == 10,
            "training_policy": "shared_base_grid_v1" if tune else "fixed_v1", "products_sha256": digest,
            "folds_sha256": sha256_file(out / "folds.csv"), "source_folds_sha256": sha256_file(folds_file) if folds_file else None,
            "n_products": len(samples), "compute_wall_ms": elapsed(started),
        }
        return _write_results(out, specs, predictions, metrics, stage_rows, expected, config, info)


def evaluate_split(train_path, test_path, out, config, specs, input_format):
    if train_path.samefile(test_path):
        raise ValueError("Train and test must be different files")
    train_digest, test_digest = sha256_file(train_path), sha256_file(test_path)
    with runtime(specs, config):
        started = perf_counter()
        arff_pair, arff_load_ms = None, None
        if input_format == "arff":
            left, y_train = read_arff(train_path, labels_required=True)
            right, y_test = read_arff(test_path, labels_required=True)
            _equal_headers(left, right)
            if train_digest == test_digest:
                import sys
                print("Warning: separate ARFF paths have identical hashes", file=sys.stderr)
            train = Table((), None, y_train, ())
            ids = tuple(f"ARFF-{n:06}" for n in range(1, len(y_test) + 1))
            test = Table(ids, None, y_test, ())
            arff_pair = left, right
            arff_load_ms = elapsed(started)
        else:
            train, test = table_for(read_products(train_path)), table_for(read_products(test_path))
            overlap = set(train.ids) & set(test.ids)
            if overlap:
                raise ValueError(f"Train and test share product ID: {min(overlap)}")
        rows, metrics, stage = evaluate_partition(train, test, out / "fold_01", 1, specs, config, arff_pair=arff_pair)
        if arff_load_ms is not None:
            stage["arff_load_ms"] += arff_load_ms
        info = {"mode": "explicit_split", "input_format": input_format, "complete_cv": False,
                "train_sha256": train_digest, "test_sha256": test_digest, "n_train": len(train.y), "n_test": len(test.y),
                "training_policy": "fixed_v1", "compute_wall_ms": elapsed(started)}
        return _write_results(out, specs, rows, metrics, [stage], {1: tuple(zip(test.ids, map(int, test.y)))}, config, info)
