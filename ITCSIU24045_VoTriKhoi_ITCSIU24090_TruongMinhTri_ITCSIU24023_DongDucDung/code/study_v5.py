"""Replay annual product decisions with nested text weights and auditable cost policies."""
import argparse
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from threadpoolctl import threadpool_limits

from data_io import read_json, read_products, sha256_file, staged_output, write_json
from revision_experiment import ROOT, choose_threshold, csv_out, read_rows
from study_experiment import alert_row, cost_threshold, logistic, matrices, stratified
from study_features import GROUPS, NAMES, crossfit_text, load_study
from study_model import FILES, STACK, sigmoid_apply, sigmoid_fit
from study_v4 import (INPUTS, WORKSPACES, RATIO, SEED, WEIGHTS, cohort_record, combine, coverage,
                      january, month_of, partition, require_hashes, top_budget)

WINDOWS = tuple((year, year + 1 if year < 2022 else None) for year in range(2016, 2023))
DRAW_COUNT = 1000
TOLERANCE = .001
PROMOTION = .003
CUTOFF = 1 / (1 + RATIO)
CANDIDATES = ("base", "context", "text", "pruned", "lean")
MODELS = (*CANDIDATES, "mixture")
AP_PAIRS = tuple((model, "base") for model in MODELS[1:]) + (("mixture", "text"),)
POLICY_PAIRS = tuple(("sigmoid", policy) for policy in
                     ("pre2018", "archived_raw", "empirical", "no_alerts", "alert_all", "top_5"))
PRUNED = [*range(6), *(NAMES.index(name) for group in ("dispersion", "recency") for name in GROUPS[group])]
EVIDENCE = ("cohorts.csv", "weights.csv", "oof.csv", "validation.csv", "test.csv", "metrics.csv",
            "intervals.csv", "test_weight_curve.csv", "coverage.json", "deployment_validation.csv",
            "deployment/metadata.json", f"deployment/{FILES['log_text']}", f"deployment/{STACK}")
BOUND_INPUTS = (*INPUTS, "models_text/metadata.json")


def fit_model(y, x, lean=False):
    model = logistic(.5)
    if lean:
        encoded = model.named_steps["standardscaler"].fit_transform(x)
        encoded[:, -3:] *= .5
        model.named_steps["logisticregression"].fit(encoded, y)
    else:
        model.fit(x, y)
    return model


def score_model(model, x, lean=False):
    if lean:
        encoded = model.named_steps["standardscaler"].transform(x)
        encoded[:, -3:] *= .5
        return model.named_steps["logisticregression"].predict_proba(encoded)[:, 1]
    return model.predict_proba(x)[:, 1]


def scores_for(data, fit, hold, seed, names=CANDIDATES):
    maps, stack_ms, _, _ = matrices(data, fit, hold, seed)
    context_n = len(NAMES)
    if "pruned" in names:
        maps["pruned"] = tuple(x[:, PRUNED] for x in maps["context"])
    if "lean" in names:
        maps["lean"] = tuple(x[:, [*PRUNED, *range(context_n, context_n + 3)]] for x in maps["text"])
    scores = {}
    for name in names:
        x, z = maps[name]
        model = fit_model(data.y[fit], x, name == "lean")
        scores[name] = score_model(model, z, name == "lean")
    return scores, stack_ms


def select_weight(y, base, text):
    curve = np.array([average_precision_score(y, combine(base, text, w)) for w in WEIGHTS])
    return WEIGHTS[np.flatnonzero(curve >= curve.max() - TOLERANCE - 1e-12)[0]], curve


def nested_oof(data, fit, seed):
    result = {key: np.full(len(fit), np.nan) for key in ("base", "text")}
    labels = np.zeros(len(fit), dtype=int)
    for fold, (train, hold) in enumerate(stratified(data.y, fit, seed, n=5), 1):
        scores, _ = scores_for(data, fit[train], fit[hold], seed, ("base", "text"))
        for name in scores:
            result[name][hold] = scores[name]
        labels[hold] = fold
    if not labels.all() or not all(np.isfinite(score).all() for score in result.values()):
        raise ValueError("Incomplete inner-fold scores")
    return result, labels


def policy_flags(score, probability, ids, learned, pre2018, archived):
    return {"sigmoid": probability >= CUTOFF, "empirical": score >= learned,
            "pre2018": score >= pre2018, "archived_raw": score >= archived,
            "top_5": top_budget(score, ids), "no_alerts": np.zeros(len(score), dtype=bool),
            "alert_all": np.ones(len(score), dtype=bool)}


def metrics(y, score, probability):
    prior = y.mean()
    binary_brier = brier_score_loss(y, score)
    binary_log = log_loss(y, score)
    return {"n": len(y), "risk": int(y.sum()), "prevalence": prior,
            "ap": average_precision_score(y, score), "brier": binary_brier, "log_loss": binary_log,
            "brier_skill": 1 - binary_brier / (prior * (1 - prior)),
            "log_loss_skill": 1 - binary_log / log_loss(y, np.full(len(y), prior)),
            "sigmoid_brier": brier_score_loss(y, probability), "sigmoid_log_loss": log_loss(y, probability)}


def replay_origin(yv, validation, y, test, ids, legacy):
    metrics_rows, decisions, calibrated = [], {}, {}
    for model in MODELS:
        raw, val = test[model], validation[model]
        slope, intercept = sigmoid_fit(yv, val)
        probability = sigmoid_apply(raw, slope, intercept)
        calibrated[model] = probability
        empirical = cost_threshold(yv, val, RATIO)
        methods = policy_flags(raw, probability, ids, empirical, *legacy)
        thresholds = dict(zip(("sigmoid", "empirical", "pre2018", "archived_raw"), (CUTOFF, empirical, *legacy)))
        general = metrics(y, raw, probability)
        for name, flags in methods.items():
            if model != "text" and name in ("pre2018", "archived_raw"):
                continue
            metrics_rows.append({"model": model, "policy": name, "threshold": thresholds.get(name, ""),
                                 "slope": slope, "intercept": intercept, **general,
                                 **alert_row(y, flags, RATIO), "alerts": int(flags.sum())})
        if model == "text":
            decisions = methods
    return metrics_rows, decisions, calibrated


def paired_intervals(y, scores, flags, origins, months, ap_pairs=AP_PAIRS):
    rng = np.random.default_rng(SEED)
    blocks = [[np.flatnonzero((origins == origin) & (months == month))
               for month in np.unique(months[origins == origin])] for origin in np.unique(origins)]
    losses = {name: np.where(y, RATIO * ~value, value) for name, value in flags.items()}
    result = {("ap", *pair): [] for pair in ap_pairs}
    if losses:
        result.update({("cost", *pair): [] for pair in POLICY_PAIRS})
    for _ in range(DRAW_COUNT):
        draw = np.concatenate([group[i] for group in blocks for i in rng.integers(len(group), size=len(group))])
        yy = y[draw]
        if not yy.any() or yy.all():
            continue
        ap = {key: average_precision_score(yy, value[draw]) for key, value in scores.items()}
        cost = {key: value[draw].mean() for key, value in losses.items()}
        for (kind, candidate, reference), values in result.items():
            estimates = ap if kind == "ap" else cost
            values.append(estimates[candidate] - estimates[reference])
    ap = {key: average_precision_score(y, value) for key, value in scores.items()}
    cost = {key: value.mean() for key, value in losses.items()}
    for (kind, candidate, reference), values in result.items():
        if len(values) < DRAW_COUNT // 2:
            raise ValueError("Too few informative month bootstrap draws")
        low, high = np.quantile(values, (.025, .975))
        estimates = ap if kind == "ap" else cost
        yield {"measure": kind, "candidate": candidate, "reference": reference, "months": sum(map(len, blocks)),
               "draws": len(values), "delta": estimates[candidate] - estimates[reference], "low": low, "high": high}


def score_rows(origin, ids, y, indices, scores, **extra):
    return [{"origin": origin, "parent_asin": ids[idx], "label": int(y[idx]),
             **{name: value[i] for name, value in scores.items()},
             **{name: value[i] for name, value in extra.items()}} for i, idx in enumerate(indices)]


def legacy_cutoffs(code):
    pre2018 = read_json(code / "runs/study_v3_transfer/manifest.json")["frozen_threshold"]
    archived = read_json(code / "models_text/metadata.json")["thresholds"]["log_text"]["cost"]
    return pre2018, archived


def release_bundle(data, end, decision, outcome, stage):
    from study_features import choose_text, fit_stack, stack_predict

    cutoff = january(2022)
    fit = np.flatnonzero(outcome < cutoff)
    val = np.flatnonzero((decision >= cutoff) & (outcome <= end))
    directory = stage / "deployment"
    directory.mkdir()
    started = perf_counter()
    train_text, val_text, options = crossfit_text(data, fit, val, SEED)
    stack_seconds = perf_counter() - started
    model = fit_model(data.y[fit], np.column_stack((data.context[fit], train_text)))
    p = score_model(model, np.column_stack((data.context[val], val_text)))
    slope, intercept = sigmoid_fit(data.y[val], p)
    prob = sigmoid_apply(p, slope, intercept)
    csv_out(stage / "deployment_validation.csv", score_rows("deployment", data.ids, data.y, val,
            {"text": p}, sigmoid=prob))
    # Refit the deterministic text transformer that produced the held-out scores.
    stack = fit_stack(data, fit, choose_text(data, fit, SEED))
    np.testing.assert_allclose(stack_predict(stack, data.text, val, data.ratings), val_text, atol=1e-10, rtol=0)
    joblib.dump(model, directory / FILES["log_text"], compress=3)
    joblib.dump(stack, directory / STACK, compress=3)
    write_json(directory / "metadata.json", {
        "version": 2, "recommended": "log_text", "products_sha256": data.manifest["products_sha256"],
        "fit_t15_before_ms": cutoff, "as_of_ms": end, "fit_n": len(fit), "validation_n": len(val),
        "fit_cohort": cohort_record("deployment", "fit", data.ids, data.y, decision, outcome, fit),
        "validation_cohort": cohort_record("deployment", "validation", data.ids, data.y, decision, outcome, val),
        "logistic_c": .5, "text_c": options[0], "text_min_df": options[1], "stack_seconds": stack_seconds,
        "sigmoid": {"slope": slope, "intercept": intercept},
        "thresholds": {"log_text": {"cost": CUTOFF, "half": .5, "f2": choose_threshold(data.y[val], prob)}},
        "checksums": {name: sha256_file(directory / name) for name in (FILES["log_text"], STACK)},
    })


def summarize_batches(batches):
    summary, intervals = [], []
    for key, y, hold, flags, probabilities, origins, months in batches:
        intervals.extend({"origin": key, **row} for row in paired_intervals(y, hold, flags, origins, months))
        if key == "pooled":
            for model in MODELS:
                summary.append({"origin": key, "model": model, "policy": "ranking", "threshold": "",
                                "slope": "", "intercept": "", **metrics(y, hold[model], probabilities[model]),
                                "alert_share": "", "precision": "", "recall": "", "cost": "", "alerts": ""})
    return summary, intervals


def pooled_batch(batches):
    return ("pooled", np.concatenate([b[1] for b in batches]),
            {name: np.concatenate([b[2][name] for b in batches]) for name in MODELS},
            {name: np.concatenate([b[3][name] for b in batches]) for name, _ in batches[0][3].items()},
            {name: np.concatenate([b[4][name] for b in batches]) for name in MODELS},
            np.concatenate([b[5] for b in batches]), np.concatenate([b[6] for b in batches]))


def run(code, data, stage):
    started = perf_counter()
    dates = read_rows(code / "data/prepared/product_dates.csv")
    if any(any(row[key] != expected[key] for key in ("parent_asin", "t10_ms", "t15_ms"))
           for row, expected in zip(data.outcomes, dates, strict=True)):
        raise ValueError("Fit-workspace dates differ from the published dates")
    decision, outcome = (np.array([int(r[k]) for r in dates]) for k in ("t10_ms", "t15_ms"))
    archive = legacy_cutoffs(code)
    tables = {name: [] for name in ("cohorts", "weights", "oof", "validation", "test", "metrics", "test_weight_curve")}
    batches = []
    for origin, stop in WINDOWS:
        fit, val, test = partition(decision, outcome, origin, stop)
        for name, indices in (("fit", fit), ("validation", val), ("test", test)):
            tables["cohorts"].append(cohort_record(origin, name, data.ids, data.y, decision, outcome, indices))
        nested, inner_fold = nested_oof(data, fit, SEED)
        weight, curve = select_weight(data.y[fit], nested["base"], nested["text"])
        tables["oof"].extend(score_rows(origin, data.ids, data.y, fit, nested, fold=inner_fold))
        tables["weights"].extend({"origin": origin, "weight": w, "oof_ap": ap, "selected": weight == w}
                                 for w, ap in zip(WEIGHTS, curve, strict=True))
        scores, _ = scores_for(data, fit, np.r_[val, test], SEED)
        scores["mixture"] = combine(scores["base"], scores["text"], weight)
        validation = {name: p[:len(val)] for name, p in scores.items()}
        hold = {name: p[len(val):] for name, p in scores.items()}
        y, ids = data.y[test], data.ids[test]
        month = np.array([month_of(t) for t in decision[test]])
        for w in WEIGHTS:
            tables["test_weight_curve"].append({"origin": origin, "weight": w,
                        "test_ap": average_precision_score(y, combine(hold["base"], hold["text"], w))})
        records, flags, probability = replay_origin(data.y[val], validation, y, hold, ids, archive)
        tables["validation"].extend(score_rows(origin, data.ids, data.y, val, validation))
        tables["test"].extend(score_rows(origin, data.ids, data.y, test, hold, month=month))
        tables["metrics"].extend({"origin": origin, **row} for row in records)
        batches.append((origin, y, hold, flags, probability, np.full(len(y), origin), month))
        print(f"{origin}: fit {len(fit):,}, calibration {len(val):,}, test {len(test):,}, text weight {weight:g}", flush=True)
    pooled, bands = summarize_batches([*batches, pooled_batch(batches)])
    tables["metrics"].extend(pooled)
    tables["intervals"] = bands
    for name, rows in tables.items():
        csv_out(stage / f"{name}.csv", rows)
    write_json(stage / "coverage.json", coverage(code, data))
    end = read_json(code / "data/revision_workspace/profile.json")["corpus_end_ms"]
    release_bundle(data, end, decision, outcome, stage)
    write_json(stage / "manifest.json", {
        "schema": 1, "windows": WINDOWS, "seed": SEED, "outer_oof_folds": 5, "draws": DRAW_COUNT,
        "weight_grid": WEIGHTS, "weight_tolerance": TOLERANCE, "promotion_ap": PROMOTION, "cost_ratio": RATIO,
        "inputs": {name: sha256_file(code / name) for name in BOUND_INPUTS},
        "fit_workspaces": {name: sha256_file(code / name) for name in WORKSPACES},
        "files": {name: sha256_file(stage / name) for name in EVIDENCE}, "seconds": perf_counter() - started,
    })


def same_rows(expected, path):
    actual = read_rows(path)
    if len(expected) != len(actual):
        raise ValueError(f"Unexpected number of rows in {path}")
    for row, recorded in zip(expected, actual, strict=True):
        if row.keys() != recorded.keys():
            raise ValueError(f"Unexpected columns in {path}")
        for key, value in row.items():
            if isinstance(value, (float, np.floating)):
                np.testing.assert_allclose(value, float(recorded[key]), rtol=0, atol=1e-9, err_msg=f"{path.name}: {key}")
            elif str(value) != recorded[key]:
                raise ValueError(f"Unexpected {key} in {path.name}")


def verify_evidence(code, evidence):
    manifest = read_json(evidence / "manifest.json")
    if (manifest["schema"], manifest["windows"], manifest["seed"], manifest["outer_oof_folds"],
            manifest["draws"], manifest["weight_grid"], manifest["weight_tolerance"], manifest["promotion_ap"],
            manifest["cost_ratio"]) != (1, [list(w) for w in WINDOWS], SEED, 5, DRAW_COUNT, list(WEIGHTS),
                                       TOLERANCE, PROMOTION, RATIO):
        raise ValueError("Unsupported annual-study protocol")
    require_hashes(code, manifest["inputs"], BOUND_INPUTS)
    require_hashes(evidence, manifest["files"], EVIDENCE)
    samples = read_products(code / "data/prepared/products.csv.gz")
    dates = read_rows(code / "data/prepared/product_dates.csv")
    ids = np.array([s.parent_asin for s in samples])
    if ids.tolist() != [r["parent_asin"] for r in dates]:
        raise ValueError("Published product dates differ from cohort")
    y = np.array([int(s.label == "RISK") for s in samples])
    decision, outcome = (np.array([int(r[k]) for r in dates]) for k in ("t10_ms", "t15_ms"))
    tables = {name: read_rows(evidence / f"{name}.csv") for name in ("oof", "validation", "test")}
    expected_counts = dict.fromkeys(tables, 0)
    cohort, weight_rows, metrics_rows, test_curve, batches = [], [], [], [], []
    seen = set()

    def verify_scores(rows, ix, names):
        if ids[ix].tolist() != [r["parent_asin"] for r in rows] or y[ix].tolist() != [int(r["label"]) for r in rows]:
            raise ValueError("Recorded score cohort is inconsistent")
        values = {name: np.array([float(r[name]) for r in rows]) for name in names}
        if any(not np.all((0 <= p) & (p <= 1)) for p in values.values()):
            raise ValueError("Scores must be finite probabilities")
        return values

    for origin, stop in WINDOWS:
        fit, val, test = partition(decision, outcome, origin, stop)
        if seen.intersection(test):
            raise ValueError("Test parent appears in multiple origins")
        seen.update(test)
        splits = dict(zip(("oof", "validation", "test"), (fit, val, test)))
        scores = {}
        for name, ix in splits.items():
            group = [r for r in tables[name] if r["origin"] == str(origin)]
            expected_counts[name] += len(ix)
            cohort.append(cohort_record(origin, "fit" if name == "oof" else name, ids, y, decision, outcome, ix))
            scores[name] = verify_scores(group, ix, ("base", "text") if name == "oof" else MODELS)
            if name == "oof":
                fold = np.zeros(len(fit), dtype=int)
                for k, (_, test_rows) in enumerate(stratified(y, fit, SEED, n=5), 1):
                    fold[test_rows] = k
                if fold.tolist() != [int(r["fold"]) for r in group]:
                    raise ValueError("Inner-fold membership differs")
            if name == "test":
                months = np.array([month_of(t) for t in decision[test]])
                if months.tolist() != [r["month"] for r in group]:
                    raise ValueError("Test month differs")
        weight, curve = select_weight(y[fit], scores["oof"]["base"], scores["oof"]["text"])
        weight_rows.extend({"origin": origin, "weight": w, "oof_ap": ap, "selected": weight == w}
                           for w, ap in zip(WEIGHTS, curve, strict=True))
        for name in ("validation", "test"):
            p = scores[name]
            np.testing.assert_allclose(p["mixture"], combine(p["base"], p["text"], weight), rtol=0, atol=1e-10)
        hold = scores["test"]
        test_curve.extend({"origin": origin, "weight": w, "test_ap": average_precision_score(y[test],
                           combine(hold["base"], hold["text"], w))} for w in WEIGHTS)
        measured, flags, probability = replay_origin(y[val], scores["validation"], y[test], hold, ids[test], legacy_cutoffs(code))
        metrics_rows.extend({"origin": origin, **row} for row in measured)
        batches.append((origin, y[test], hold, flags, probability, np.full(len(test), origin), months))
    if any(len(tables[name]) != n for name, n in expected_counts.items()):
        raise ValueError("Unexpected score rows")
    pooled, bands = summarize_batches([*batches, pooled_batch(batches)])
    for name, rows in (("cohorts", cohort), ("weights", weight_rows), ("test_weight_curve", test_curve),
                       ("metrics", metrics_rows + pooled), ("intervals", bands)):
        same_rows(rows, evidence / f"{name}.csv")
    bound = evidence / "deployment"
    meta = read_json(bound / "metadata.json")
    release_rows = read_rows(evidence / "deployment_validation.csv")
    if (meta["version"], meta["recommended"], meta["fit_t15_before_ms"], meta["products_sha256"]) != (
            2, "log_text", january(2022), manifest["inputs"]["data/prepared/products.csv.gz"]):
        raise ValueError("Unexpected calibrated bundle metadata")
    fit = np.flatnonzero(outcome < meta["fit_t15_before_ms"])
    val = np.flatnonzero((decision >= meta["fit_t15_before_ms"]) & (outcome <= meta["as_of_ms"]))
    for split, ix in (("fit", fit), ("validation", val)):
        if meta[f"{split}_cohort"] != cohort_record("deployment", split, ids, y, decision, outcome, ix):
            raise ValueError("Deployment cohort differs")
        if meta[f"{split}_n"] != len(ix):
            raise ValueError("Deployment population count differs")
    release_score = verify_scores(release_rows, val, ("text", "sigmoid"))
    cal = sigmoid_fit(y[val], release_score["text"])
    prob = sigmoid_apply(release_score["text"], *cal)
    np.testing.assert_allclose(prob, release_score["sigmoid"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(cal, (meta["sigmoid"]["slope"], meta["sigmoid"]["intercept"]), rtol=0, atol=1e-10)
    if meta["thresholds"]["log_text"] != {"cost": CUTOFF, "half": .5, "f2": choose_threshold(y[val], prob)}:
        raise ValueError("Deployment policy differs")
    require_hashes(bound, meta["checksums"], (FILES["log_text"], STACK))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--verify", type=Path)
    options = parser.parse_args()
    with threadpool_limits(limits=2):
        if options.verify:
            verify_evidence(ROOT, options.verify.resolve())
            print("Verified annual cohorts, nested weight selection, calibration, metrics, intervals and bundle checksums.")
        else:
            with staged_output(options.out.resolve()) as stage:
                data = load_study(ROOT / "data/prepared", ROOT / "data/revision_workspace", ROOT / "data/study_workspace")
                run(ROOT, data, stage)
                verify_evidence(ROOT, stage)

