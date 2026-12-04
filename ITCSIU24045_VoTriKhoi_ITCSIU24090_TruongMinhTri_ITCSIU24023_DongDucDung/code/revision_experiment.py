"""Repeat paired review-risk comparisons with richer decision-time inputs."""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from time import perf_counter

from catboost import CatBoostClassifier, CatBoostRegressor
import numpy as np
from scipy.special import betaln
from scipy.sparse import csr_matrix
from scipy.stats import betabinom, t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, fbeta_score,
                             log_loss, mean_absolute_error, precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import load_config
from data_io import read_json, read_products, sha256_file, staged_output, write_csv, write_json
from evaluation import compute_metrics, environment, load_folds
from features import BASE_FEATURE_NAMES, make_matrix
from models import REGISTRY
from revision_data import CONTEXT_NAMES, HISTORY_NAMES
from revision_features import SequenceFeatures, stacked_text, text_counts

ROOT = Path(__file__).resolve().parent
REPEATED = ("cat_base", "cat_history", "cat_context", "cat_sequence", "cat_text", "cat_full")
CONTRASTS = (("cat_history", "cat_base"), ("cat_context", "cat_history"),
             ("cat_sequence", "cat_context"), ("cat_text", "cat_context"),
             ("cat_full", "cat_text"), ("cat_full", "cat_base"))
TUNING = (
    {"depth": 3, "learning_rate": .06, "l2_leaf_reg": 8, "iterations": 350},
    {"depth": 4, "learning_rate": .04, "l2_leaf_reg": 12, "iterations": 450},
    {"depth": 4, "learning_rate": .05, "l2_leaf_reg": 6, "iterations": 350, "auto_class_weights": "Balanced"},
    {"depth": 5, "learning_rate": .04, "l2_leaf_reg": 16, "iterations": 400, "auto_class_weights": "SqrtBalanced"},
)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def csv_out(path, rows):
    write_csv(path, tuple(rows[0]), rows)


@dataclass
class Data:
    ids: np.ndarray
    samples: list
    text: csr_matrix
    base: np.ndarray
    history: np.ndarray
    context: np.ndarray
    outcomes: list
    y: np.ndarray
    counts: np.ndarray
    sequences: SequenceFeatures


def load_data(products, workspace):
    profile = read_json(workspace / "profile.json")
    if sha256_file(products) != profile["products_sha256"]:
        raise ValueError("The revision workspace does not match the prepared product file")
    samples = read_products(products)
    numeric = read_rows(workspace / "history_context.csv")
    outcomes = read_rows(workspace / "outcomes.csv")
    with gzip.open(workspace / "history_text.jsonl.gz", "rt", encoding="utf-8") as stream:
        documents = [json.loads(line) for line in stream]
    ids = [sample.parent_asin for sample in samples]
    if any(ids != other for other in ([row["parent_asin"] for row in numeric], [row["parent_asin"] for row in outcomes],
                                      [row[0] for row in documents])):
        raise ValueError("Revision inputs have inconsistent product order or membership")
    base = make_matrix(sample.history for sample in samples)
    extended = np.array([[float(row[key]) for key in (*HISTORY_NAMES, *CONTEXT_NAMES)] for row in numeric])
    history = np.column_stack((base, extended[:, :len(HISTORY_NAMES)]))
    return Data(np.array(ids), samples, text_counts(doc for _, doc in documents),
                base, history, np.column_stack((base, extended)), outcomes,
                np.array([sample.label == "RISK" for sample in samples], dtype=int),
                np.array([sample.future_low_count for sample in samples]), SequenceFeatures(samples))


def beta_risk(low_count, mean, strength):
    # Integrate the Binomial tail over the Beta posterior instead of plugging in its mean.
    a = low_count + strength * np.clip(mean, 1e-5, 1 - 1e-5)
    b = 10 - low_count + strength * (1 - np.clip(mean, 1e-5, 1 - 1e-5))
    return 1 - np.exp(betaln(a, b + 5) - betaln(a, b)) - 5 * np.exp(betaln(a + 1, b + 4) - betaln(a, b))


def assembled(data, train, test, seed):
    start = perf_counter()
    sequence_train, sequence_test, patterns = data.sequences.fit_transform(train, test, data.y)
    sequence_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    text_train, text_test = stacked_text(data.text, data.y, train, test, seed)
    text_ms = (perf_counter() - start) * 1000
    matrices = {}
    for name, array in (("cat_base", data.base), ("cat_history", data.history), ("cat_context", data.context)):
        matrices[name] = (array[train], array[test], 0.0)
    for name, extras, cost in (
        ("cat_sequence", (sequence_train, sequence_test), sequence_ms),
        ("cat_text", (text_train, text_test), text_ms),
        ("cat_full", (np.column_stack((sequence_train, text_train)), np.column_stack((sequence_test, text_test))),
         sequence_ms + text_ms),
    ):
        matrices[name] = (np.column_stack((data.context[train], extras[0])),
                          np.column_stack((data.context[test], extras[1])), cost)
    return matrices, patterns


def cat(config, seed, **changes):
    params = dict(config["catboost"], random_seed=seed)
    params.update(changes)
    return CatBoostClassifier(**params)


def choose_threshold(y, scores, cost=False):
    if cost:
        order = np.argsort(-scores, kind="stable")
        positives = np.cumsum(y[order])
        count = np.arange(1, len(scores) + 1)
        end = np.r_[scores[order][1:] != scores[order][:-1], True]
        candidates = np.flatnonzero(end)
        costs = 3 * (y.sum() - positives) + count - positives
        best = candidates[np.argmin(costs[candidates])]
        return float(scores[order][best]) if costs[best] < 3 * y.sum() else float(np.nextafter(scores.max(), np.inf))
    prec, rec, thresholds = precision_recall_curve(y, scores)
    f2 = 5 * prec[:-1] * rec[:-1] / np.maximum(4 * prec[:-1] + rec[:-1], 1e-12)
    best = np.flatnonzero(np.isclose(f2, f2.max(), atol=1e-12, rtol=0))[-1]
    return float(thresholds[best])


def logit_input(scores):
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    return (np.log(clipped) - np.log1p(-clipped)).reshape(-1, 1)


def thresholds_from_oof(y, oof, test_scores):
    calibration = LogisticRegression(C=100, random_state=42).fit(logit_input(oof), y)
    calibrated_oof = calibration.predict_proba(logit_input(oof))[:, 1]
    calibrated_test = calibration.predict_proba(logit_input(test_scores))[:, 1]
    return calibrated_test, choose_threshold(y, calibrated_oof), choose_threshold(y, calibrated_oof, cost=True)


def budget_metrics(y, scores, ids):
    order = np.lexsort((ids, -scores))
    result = {}
    for percent in (1, 5, 10):
        k = max(1, int(np.ceil(len(y) * percent / 100)))
        captured = int(y[order[:k]].sum())
        result[f"precision_top_{percent}"] = captured / k
        result[f"recall_top_{percent}"] = captured / int(y.sum())
    return result


def measure(y, score, ids, threshold=.5):
    predicted = score >= threshold
    metrics = compute_metrics(y, score, predicted)
    prevalence = float(y.mean())
    return {**metrics, "threshold": threshold, "ap_lift": metrics["ap_risk"] / prevalence,
            "ap_normalized": (metrics["ap_risk"] - prevalence) / (1 - prevalence),
            "roc_auc": roc_auc_score(y, score), "f1_risk": f1_score(y, predicted, zero_division=0),
            "f2_risk": fbeta_score(y, predicted, beta=2, zero_division=0),
            "alert_share": float(predicted.mean()), "cost_per_product": float((3 * metrics["fn"] + metrics["fp"]) / len(y)),
            "brier": brier_score_loss(y, score), "log_loss": log_loss(y, score),
            **budget_metrics(y, score, ids)}


def fit_and_score(estimator, inputs, y):
    start = perf_counter()
    estimator.fit(inputs[0], y)
    fit_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    p = estimator.predict_proba(inputs[1])[:, 1]
    predict_ms = (perf_counter() - start) * 1000
    return p, fit_ms, predict_ms


def inner_models(data, train, config, seed, tune):
    """Generate outer-train OOF decisions. Every inner model builds an independent stack."""
    oof = np.empty(len(train))
    search = defaultdict(list)
    start = perf_counter()
    for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(train, data.y[train]):
        train_part, validation = train[a], train[b]
        inputs, _ = assembled(data, train_part, validation, seed)
        x_train, x_val, _ = inputs["cat_full"]
        oof[b], _, _ = fit_and_score(cat(config, seed), (x_train, x_val), data.y[train_part])
        if tune:
            for index, parameters in enumerate(TUNING):
                candidate = cat(config, seed, **parameters)
                candidate.fit(x_train, data.y[train_part], eval_set=(x_val, data.y[validation]),
                              early_stopping_rounds=30, use_best_model=True)
                p = candidate.predict_proba(x_val)[:, 1]
                search[index].append((average_precision_score(data.y[validation], p), candidate.tree_count_))
    return oof, search, (perf_counter() - start) * 1000


def paired_intervals(metrics, contrasts=CONTRASTS):
    lookup = {(r["repeat"], r["fold"], r["model"]): r for r in metrics}
    compared = []
    for candidate, reference in contrasts:
        involved = [r for r in metrics if r["model"] == candidate and (r["repeat"], r["fold"], reference) in lookup]
        delta = np.array([r["ap_risk"] - lookup[r["repeat"], r["fold"], reference]["ap_risk"] for r in involved])
        if len(delta) < 2:
            continue
        n = len(delta)
        ratio = np.mean([r["n_test"] / r["n_train"] for r in involved])
        se = float(delta.std(ddof=1) * np.sqrt(1 / n + ratio))
        mean = float(delta.mean())
        margin = float(student_t.ppf(.975, n - 1) * se)
        p = float(2 * student_t.sf(abs(mean / se), n - 1)) if se else float(mean == 0)
        compared.append({"candidate": candidate, "reference": reference, "pairs": n, "delta_ap": mean,
                         "ci_low": mean - margin, "ci_high": mean + margin, "p_raw": p,
                         "positive_folds": int((delta > 0).sum())})
    adjusted = 0.0
    for i, row in enumerate(sorted(compared, key=lambda item: item["p_raw"])):
        adjusted = max(adjusted, min(1.0, row["p_raw"] * (len(compared) - i)))
        row["p_holm"] = adjusted
    return compared


def summarize(metrics):
    groups = defaultdict(list)
    for row in metrics:
        groups[(row["repeat"], row["model"])].append(row)
    rows = []
    for (repeat, model), items in groups.items():
        measures = tuple(key for key in items[0] if key not in ("repeat", "fold", "model", "n_train", "n_test"))
        later = [row["pipeline_ms"] for row in items if row["fold"] != 1] or [row["pipeline_ms"] for row in items]
        rows.append({"repeat": repeat, "model": model, "folds": len(items),
                     **{key: float(np.mean([row[key] for row in items])) for key in measures},
                     "ap_sd": float(np.std([row["ap_risk"] for row in items], ddof=1)) if len(items) > 1 else 0.0,
                     "pipeline_median_ms": float(np.median(later)), "pipeline_p95_ms": float(np.quantile(later, .95))})
    return rows


def alternate_labels(data, train, test, config, seed, repeat, fold):
    rows = []
    reg = CatBoostRegressor(iterations=260, depth=4, learning_rate=.05, thread_count=2, verbose=False,
                            random_seed=seed, allow_writing_files=False)
    reg.fit(data.context[train], data.counts[train])
    count_pred = np.clip(reg.predict(data.context[test]), 0, 5)
    rows.append({"repeat": repeat, "fold": fold, "label": "count_0_to_5", "n_train": len(train), "n_test": len(test),
                 "prevalence": float(data.y[test].mean()), "ap": average_precision_score(data.y[test], count_pred),
                 "mae": mean_absolute_error(data.counts[test], count_pred)})
    for target in ("risk_10", "risk_180"):
        labels = np.array([int(row[target]) if row[target] else -1 for row in data.outcomes])
        fit, val = train[labels[train] >= 0], test[labels[test] >= 0]
        score, _, _ = fit_and_score(cat(config, seed), (data.context[fit], data.context[val]), labels[fit])
        rows.append({"repeat": repeat, "fold": fold, "label": target, "n_train": len(fit), "n_test": len(val),
                     "prevalence": float(labels[val].mean()), "ap": average_precision_score(labels[val], score), "mae": ""})
    return rows


def run(data, config, reference, output, repeats, only_fold=None):
    metrics, predictions, patterns, search_rows, alt_rows, importances = [], [], [], [], [], []
    saved_folds = load_folds(reference / "folds.csv", data.samples)
    original = np.array([saved_folds[pid] for pid in data.ids])
    splits = [[(np.flatnonzero(original != fold), np.flatnonzero(original == fold)) for fold in range(1, 11)]]
    for seed in range(43, 42 + repeats):
        splits.append(list(StratifiedKFold(10, shuffle=True, random_state=seed).split(data.base, data.y)))
    with staged_output(output) as stage:
        for repeat, partitions in enumerate(splits, 1):
            seed = 41 + repeat
            for fold, (train, test) in enumerate(partitions, 1):
                if only_fold and fold != only_fold:
                    continue
                matrices, mined = assembled(data, train, test, seed)
                y, ids = data.y[test], data.ids[test]

                def record(name, score, fit_ms=0.0, predict_ms=0.0, features_ms=0.0, threshold=.5, search_ms=0.0):
                    metrics.append({"repeat": repeat, "fold": fold, "model": name, "n_train": len(train),
                                    "n_test": len(test), **measure(y, score, ids, threshold), "fit_ms": fit_ms,
                                    "prediction_ms": predict_ms, "feature_ms": features_ms, "search_ms": search_ms,
                                    "pipeline_ms": fit_ms + predict_ms + features_ms + search_ms})
                    if repeat == 1:
                        predictions.extend({"fold": fold, "model": name, "parent_asin": pid, "y": int(label),
                                            "score": float(p), "prediction": int(p >= threshold)}
                                           for pid, label, p in zip(ids, y, score, strict=True))

                for name in REPEATED:
                    x_train, x_test, feature_ms = matrices[name]
                    estimator = cat(config, seed)
                    prediction = fit_and_score(estimator, (x_train, x_test), data.y[train])
                    record(name, *prediction, feature_ms)
                    if name == "cat_full" and repeat == 1:
                        full_score = prediction[0]
                        importance_names = (*BASE_FEATURE_NAMES, *HISTORY_NAMES, *CONTEXT_NAMES,
                                            *(f"count {row['pattern']}" for row in mined),
                                            *(f"latest {row['pattern']}" for row in mined), "text score")
                        importances.extend({"fold": fold, "feature": feature, "importance": float(weight)}
                                           for feature, weight in zip(importance_names, estimator.feature_importances_, strict=True))
                if repeat == 1:
                    patterns.extend({"fold": fold, **row} for row in mined)
                    record("low_ratio", data.base[test, 1])
                    record("inverse_mean", (5 - data.base[test, 0]) / 4)
                    prior_mean = data.base[train, 1].mean()
                    strengths = (2, 5, 10, 20, 50)
                    historical = np.rint(data.base[train, 1] * 10).astype(int)
                    strength = max(strengths, key=lambda s: betabinom.logpmf(historical, 10, prior_mean * s,
                                                                             (1 - prior_mean) * s).sum())
                    record("beta_binomial", beta_risk(data.base[test, 1] * 10, prior_mean, strength))
                    logistic_inputs = np.delete(data.base, 3, axis=1)
                    lr = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
                    record("logistic", *fit_and_score(lr, (logistic_inputs[train], logistic_inputs[test]), data.y[train]))
                    xgb_options = dict(config["xgboost"], random_state=seed, reg_lambda=8, min_child_weight=5,
                                       monotone_constraints=(-1, 1, 0, 0, 0, 0))
                    record("xgb_monotone", *fit_and_score(XGBClassifier(**xgb_options),
                                                         (data.base[train], data.base[test]), data.y[train]))
                    oof, search, nested_ms = inner_models(data, train, config, seed, tune=True)
                    calibrated, f2, cost = thresholds_from_oof(data.y[train], oof, full_score)
                    record("cat_full_calibrated", calibrated, search_ms=nested_ms)
                    record("cat_full_f2", calibrated, threshold=f2, search_ms=nested_ms)
                    record("cat_full_cost", calibrated, threshold=cost, search_ms=nested_ms)
                    chosen = max(search, key=lambda index: np.mean([row[0] for row in search[index]]))
                    for index, observations in search.items():
                        search_rows.append({"fold": fold, "candidate": index, "chosen": index == chosen,
                                            "parameters": json.dumps(TUNING[index], sort_keys=True),
                                            "inner_ap": float(np.mean([row[0] for row in observations])),
                                            "median_trees": int(np.median([row[1] for row in observations]))})
                    selected = dict(TUNING[chosen], iterations=int(np.median([row[1] for row in search[chosen]])))
                    xt, xv, setup = matrices["cat_full"]
                    record("cat_tuned_full", *fit_and_score(cat(config, seed, **selected), (xt, xv), data.y[train]),
                           setup, search_ms=nested_ms)
                    alt_rows.extend(alternate_labels(data, train, test, config, seed, repeat, fold))
                print(f"Revision repeat {repeat} fold {fold:02}", flush=True)
        pairs = paired_intervals(metrics)
        if only_fold is None:
            achieved = defaultdict(set)
            for row in predictions:
                pid = row["parent_asin"]
                if row["fold"] != saved_folds[pid] or pid in achieved[row["model"]]:
                    raise RuntimeError("Prediction has an invalid fold or repeated held-out product")
                achieved[row["model"]].add(pid)
            if not achieved or any(ids != set(data.ids) for ids in achieved.values()):
                raise RuntimeError("A complete evaluation must score every product once per model")
        for name, rows in (
            ("metrics", metrics), ("predictions", predictions), ("patterns", patterns), ("inner_search", search_rows),
            ("alternate_outcomes", alt_rows), ("feature_importance", importances), ("summary", summarize(metrics)),
            ("paired_intervals", pairs),
        ):
            if rows:
                csv_out(stage / f"{name}.csv", rows)
        write_json(stage / "run_info.json", {"complete": only_fold is None, "repeats": repeats,
                                             "models_repeated": REPEATED,
                                             "environment": environment([REGISTRY["catboost"], REGISTRY["xgboost"]]),
                                             "folds_sha256": sha256_file(reference / "folds.csv")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    cli.add_argument("--workspace", type=Path, default=ROOT / "data/revision_workspace")
    cli.add_argument("--reference", type=Path, default=ROOT / "runs/experiment_01")
    cli.add_argument("--config", type=Path, default=ROOT / "config.appliances.json")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    cli.add_argument("--fold", type=int, choices=range(1, 11))
    args = cli.parse_args()
    run(load_data(args.prepared / "products.csv.gz", args.workspace), load_config(args.config),
        args.reference.resolve(), args.out.resolve(), args.repeats, args.fold)
