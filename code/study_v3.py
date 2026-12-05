"""Paired review-signal and feature-size experiments on the locked product folds."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import hstack
from scipy.special import logit
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from data_io import sha256_file, staged_output, write_json
from evaluation import load_folds
from revision_experiment import ROOT, csv_out, read_rows, choose_threshold
from study_complaints import Complaints
from study_experiment import alert_row, cost_threshold, logistic, matrices, slices, stratified
from study_features import GROUPS, NAMES, TEXT_NAMES, fit_channel, load_study, text_predict


def probability(y, x, z, c=.5):
    return logistic(c).fit(x, y).predict_proba(z)[:, 1]


def reduced_text(data, train, test, pairs):
    train_scores = np.empty((len(train), 4))
    scores = []
    for j, matrix in enumerate(data.text[:4]):
        for a, b in pairs:
            model = fit_channel(matrix[train[a]], data.y[train[a]], .5, 3)
            train_scores[b, j] = text_predict(model, matrix[train[b]])
        scores.append(text_predict(fit_channel(matrix[train], data.y[train], .5, 3), matrix[test]))
    return train_scores, np.column_stack(scores)


def complaint_oof(complaints, train, test, pairs):
    x = np.empty((len(train), 7))
    for a, b in pairs:
        x[b] = complaints.features(train[a], train[b])
    return x, complaints.features(train, test)


def grouped_permutation(estimator, matrix, y, groups, seed):
    generator = np.random.default_rng(seed)
    base = average_precision_score(y, estimator.predict_proba(matrix)[:, 1])
    shuffled = matrix.copy()
    for name, cols in groups.items():
        drops = []
        for _ in range(20):
            shuffled[:, cols] = matrix[generator.permutation(len(y))][:, cols]
            drops.append(base - average_precision_score(y, estimator.predict_proba(shuffled)[:, 1]))
        shuffled[:, cols] = matrix[:, cols]
        yield name, float(np.mean(drops))


def heldout_validation(data, train, seed, c):
    scores = np.empty(len(train))
    for a, b in stratified(data.y, train, seed):
        fit, targets = train[a], train[b]
        x, z = matrices(data, fit, targets, seed)[0]["text"]
        scores[b] = probability(data.y[fit], x, z, c)
    return scores


def logits(scores):
    return logit(np.clip(scores, 1e-6, 1 - 1e-6)).reshape(-1, 1)


def policy_rows(y, train_y, p, train_p, fold):
    flags = []
    for name, threshold in (("half", .5), ("f2", choose_threshold(train_y, train_p)),
                            ("cost", cost_threshold(train_y, train_p, 3))):
        flags.append({"fold": fold, "policy": name, "threshold": threshold, **alert_row(y, p >= threshold, 3)})
    calibration = LogisticRegression(C=1000).fit(logits(train_p), train_y)
    calibrated = calibration.predict_proba(logits(p))[:, 1]
    return flags, calibrated


def variants(data, complaints, train, test, maps, pairs, c, seed):
    y = data.y[train]
    x, z = maps["text"]
    n = len(NAMES)
    numeric = [NAMES.index(name) for group in ("dispersion", "recency") for name in GROUPS[group]]
    hist = np.eye(5)[data.ratings-1].sum(1)
    prune = np.column_stack((hist, data.context[:, numeric]))
    lean_x, lean_z = (np.column_stack((flat, text[:, n:])) for flat, text in ((prune[train], x), (prune[test], z)))
    yield "pruned", probability(y, lean_x, lean_z, c), 0.
    yield "pruned_numeric", probability(y, prune[train], prune[test], c), 0.
    for j, name in enumerate(TEXT_NAMES):
        keep = np.delete(np.arange(x.shape[1]), n+j)
        yield f"drop_{name}", probability(y, x[:, keep], z[:, keep], c), 0.
    yield "drop_review_group", probability(y, x[:, :n+5], z[:, :n+5], c), 0.
    start = perf_counter()
    small_x, small_z = reduced_text(data, train, test, pairs)
    small_score = probability(y, np.column_stack((prune[train], small_x)), np.column_stack((prune[test], small_z)), c)
    yield "pruned_four_views", small_score, perf_counter()-start
    begin = perf_counter()
    seen_x, seen_z = complaint_oof(complaints, train, test, pairs)
    yield "complaints", probability(y, np.column_stack((x, seen_x)), np.column_stack((z, seen_z)), c), perf_counter()-begin
    yield "lexicon", probability(y, np.column_stack((x, complaints.lexical[train])),
                                 np.column_stack((z, complaints.lexical[test])), c), 0.
    yield "lean_complaints", probability(y, np.column_stack((prune[train], seen_x, complaints.lexical[train])),
                                          np.column_stack((prune[test], seen_z, complaints.lexical[test])), c), 0.
    low = np.minimum(4, (data.ratings <= 2).sum(1))
    bins = np.eye(5)[low]
    ax, az = np.column_stack((x, bins[train], (low[train, None] <= 2)*x[:, n:])), np.column_stack((z, bins[test], (low[test, None] <= 2)*z[:, n:]))
    # Rebuild inner text scores before choosing the interaction regularization.
    options = ((.01, "l2", None), (.1, "l2", None), (1., "l2", None),
               (.1, "l1", None), (1., "l1", None), (.1, "elasticnet", .5), (1., "elasticnet", .5))
    def regularized(train_x, train_y, test_x, option):
        strength, penalty, ratio = option
        scaler = StandardScaler().fit(train_x)
        model = LogisticRegression(C=strength, penalty=penalty, l1_ratio=ratio,
                                   solver="saga" if ratio else "liblinear", max_iter=1000, random_state=seed)
        return model.fit(scaler.transform(train_x), train_y).predict_proba(scaler.transform(test_x))[:, 1]
    # Freeze the final held-out fold and select on one smaller inner-fit/validation pair.
    a, b = pairs[0]
    inner_fit, inner_test = train[a], train[b]
    inner_x, inner_z = matrices(data, inner_fit, inner_test, seed)[0]["text"]
    inner_x = np.column_stack((inner_x, bins[inner_fit], (low[inner_fit, None] <= 2)*inner_x[:, n:]))
    inner_z = np.column_stack((inner_z, bins[inner_test], (low[inner_test, None] <= 2)*inner_z[:, n:]))
    best = max(options, key=lambda option: average_precision_score(y[b], regularized(inner_x, y[a], inner_z, option)))
    yield "interactions_fixed", probability(y, ax, az, c), 0.
    yield "interactions_regularized", regularized(ax, y, az, best), 0.
    numeric_scaler = StandardScaler().fit(data.context[train])
    tfidf = TfidfTransformer(sublinear_tf=True).fit(data.text[0][train])
    def joint(ids):
        return hstack((numeric_scaler.transform(data.context[ids]), tfidf.transform(data.text[0][ids])), format="csr")
    joint_model = LogisticRegression(C=.5, solver="liblinear").fit(joint(train), y)
    yield "joint_numeric_text", joint_model.predict_proba(joint(test))[:, 1], 0.


def run(data, complaint_path, reference, archive, stage, repeat, only_fold=None):
    begin = perf_counter()
    complaints = Complaints(complaint_path, data)
    if complaints.manifest["before_ms"] is not None:
        raise ValueError("The random-fold experiment requires the complete review counters")
    locked = load_folds(reference / "folds.csv", data.samples)
    fold_assignment = np.array([locked[pid] for pid in data.ids])
    seed = 41 + repeat
    split = ([(np.flatnonzero(fold_assignment != fold), np.flatnonzero(fold_assignment == fold)) for fold in range(1, 11)]
             if repeat == 1 else stratified(data.y, np.arange(len(data.ids)), seed, n=10))
    settings = {int(r["fold"]): r for r in read_rows(archive / "settings.csv") if int(r["repeat"]) == repeat and r["log_text_c"]}
    rows, score_rows, policies, calibration, importance, slice_rows = ([] for _ in range(6))
    for fold, (train, test) in enumerate(split, 1):
        if only_fold is not None and fold != only_fold:
            continue
        start = perf_counter()
        maps, stack_ms, pairs, _ = matrices(data, train, test, seed)
        c = float(settings[fold]["log_text_c"])
        x, z = maps["text"]
        model = logistic(c).fit(x, data.y[train])
        p = model.predict_proba(z)[:, 1]
        y = data.y[test]
        local = [("log_text", p, stack_ms / 1000)]
        local.extend(variants(data, complaints, train, test, maps, pairs, c, seed))
        if repeat == 1:
            train_scores = heldout_validation(data, train, seed, c)
            flags, calibrated = policy_rows(y, data.y[train], p, train_scores, fold)
            policies.extend(flags)
            formula = {"rating": [0, 1, 2, 3, 4, *[NAMES.index(k) for family in ("dispersion", "recency") for k in GROUPS[family]]],
                       "text": list(range(len(NAMES), z.shape[1]))}
            for name, value in grouped_permutation(model, z, y, formula, 42 + fold):
                importance.append({"fold": fold, "group": name, "ap_drop": value})
            for name, pp in (("raw", p), ("sigmoid", calibrated)):
                calibration.append({"fold": fold, "model": name, "brier": brier_score_loss(y, pp), "log_loss": log_loss(y, pp)})
                for idx, prob in zip(test, pp, strict=True):
                    score_rows.append({"fold": fold, "model": name, "parent_asin": data.ids[idx],
                                       "label": int(data.y[idx]), "score": prob})
        for name, prob, seconds in local:
            rows.append({"repeat": repeat, "fold": fold, "model": name, "n_train": len(train), "n_test": len(test),
                         "ap_risk": average_precision_score(y, prob), "seconds": seconds})
            if repeat == 1 and name in {"log_text", "complaints", "lexicon", "lean_complaints", "pruned_four_views"}:
                slice_rows.extend(slices(data, test, prob, name, fold))
        print(f"Repeat {repeat} fold {fold:02} ({perf_counter()-start:.1f}s)", flush=True)
    for name, contents in (("metrics", rows), ("scores", score_rows), ("policies", policies), ("calibration", calibration),
                           ("permutation", importance), ("slices", slice_rows)):
        if contents:
            csv_out(stage / f"{name}.csv", contents)
    write_json(stage / "manifest.json", {**complaints.manifest, "folds_sha256": sha256_file(reference / "folds.csv"),
               "repeat": repeat, "complete": only_fold is None, "elapsed_seconds": perf_counter()-begin})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--repeat", type=int, choices=(1, 2, 3), required=True)
    cli.add_argument("--fold", type=int, choices=range(1, 11))
    args = cli.parse_args()
    with staged_output(args.out.resolve()) as stage, threadpool_limits(limits=2):
        data = load_study(ROOT / "data/prepared", ROOT / "data/revision_workspace", ROOT / "data/study_workspace")
        run(data, ROOT / "data/study_workspace/complaints", ROOT / "runs/experiment_01", ROOT / "runs/study_cv",
            stage, args.repeat, args.fold)
