"""Run learning curves, capacity comparisons, and a label-censored shadow audit."""
import argparse
from collections import defaultdict
import gzip
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from config import load_config, parse_json, utc_ms
from data_io import clean_id, read_json, read_products, sha256_file, staged_output, write_json
from evaluation import load_folds
from features import base_features
from preparation import normalize_review
from revision_experiment import ROOT, csv_out, read_rows
from revision_model import encode_input
from study_experiment import matrices, stratified
from study_features import NAMES, load_study
from study_model import Predictor
from study_v4 import combine, partition, require_hashes
from study_v5 import CUTOFF, SEED, fit_model, nested_oof, paired_intervals, scores_for, score_model, select_weight

SETTINGS = ("learning", "cv", "shadow", "pairs")
FILES = {"learning": ("learning.csv", "fit_sensitivity.csv"),
         "cv": ("random_five.csv", "capacity_ci.csv", "coefficient_signs.csv"),
         "shadow": ("shadow.json", "shadow_scores.csv"), "pairs": ("lean.csv",)}


def lean_intervals(code):
    rows = read_rows(code / "runs/study_v5/test.csv")
    y = np.array([int(row["label"]) for row in rows])
    score = {name: np.array([float(row[name]) for row in rows]) for name in ("lean", "text", "mixture")}
    origins, months = (np.array([row[key] for row in rows]) for key in ("origin", "month"))
    return list(paired_intervals(y, score, {}, origins, months, (("lean", "text"), ("lean", "mixture"))))


def stratified_subset(y, indices, size, seed):
    if size > len(indices):
        raise ValueError("Requested more observations than the source pool")
    rng = np.random.default_rng(seed)
    positive = rng.permutation(indices[y[indices] == 1])
    negative = rng.permutation(indices[y[indices] == 0])
    n_positive = round(size * len(positive) / len(indices))
    return np.sort(np.r_[positive[:n_positive], negative[:size - n_positive]])


def learning(data, stage):
    decision, outcome = (np.array([int(r[k]) for r in data.outcomes]) for k in ("t10_ms", "t15_ms"))
    pool, _, test = partition(decision, outcome, 2022, None)
    rows, stability = [], []
    for seed in (42, 43, 44):
        for size in (3836, 6544, 11430):
            # Full-pool fits can still vary because the cross-fitting partitions change.
            train = stratified_subset(data.y, pool, size, seed)
            scores, stack = scores_for(data, train, test, seed, ("base", "text"))
            rows.append({"design": "fixed_2022", "seed_or_fold": seed, "fit": size, "test": len(test),
                         "base_ap": average_precision_score(data.y[test], scores["base"]),
                         "text_ap": average_precision_score(data.y[test], scores["text"]), "stack_ms": stack})
            if size == 6544:
                oof, _ = nested_oof(data, train, seed)
                w, _ = select_weight(data.y[train], oof["base"], oof["text"])
                p = combine(scores["base"], scores["text"], w)
                stability.append({"seed": seed, "fit": size, "weight": w,
                                  "mixture_minus_base": average_precision_score(data.y[test], p) - rows[-1]["base_ap"]})
        print(f"2022+ learning curve seed {seed} complete", flush=True)
    all_ids = np.arange(len(data.ids))
    for fold, (pool, test) in enumerate(stratified(data.y, all_ids, SEED, 5), 1):
        for size in (2500, 5000, 8000, 11000, 14000):
            train = stratified_subset(data.y, pool, size, SEED)
            scores, stack = scores_for(data, train, test, SEED, ("base", "text"))
            rows.append({"design": "random_five", "seed_or_fold": fold, "fit": size, "test": len(test),
                         "base_ap": average_precision_score(data.y[test], scores["base"]),
                         "text_ap": average_precision_score(data.y[test], scores["text"]), "stack_ms": stack})
        print(f"Random-CV learning curve fold {fold} complete", flush=True)
    csv_out(stage / "learning.csv", rows)
    csv_out(stage / "fit_sensitivity.csv", stability)


def capacity(code):
    records = read_rows(code / "runs/study_cv/predictions.csv")
    paired = defaultdict(dict)
    for row in records:
        if row["model"] in ("log_base", "log_text"):
            key = row["fold"], row["parent_asin"], int(row["label"])
            if row["model"] in paired[key]:
                raise ValueError("Duplicate archived cross-validation score")
            paired[key][row["model"]] = float(row["score"])
    batches = []
    for fold in sorted({key[0] for key in paired}, key=int):
        keys = [key for key in paired if key[0] == fold]
        ids = np.array([k[1] for k in keys])
        y = np.array([k[2] for k in keys])
        p = {name: np.array([paired[k][name] for k in keys]) for name in ("log_base", "log_text")}
        batches.append((ids, y, p))
    if len(batches) != 10:
        raise ValueError("The capacity comparison requires ten archived folds")

    def difference(draws):
        gaps = dict.fromkeys((1, 5, 10, 20, 30), 0.)
        for (ids, y, p), draw in zip(batches, draws, strict=True):
            indices = {name: np.lexsort((ids[draw], -score[draw])) for name, score in p.items()}
            for budget in gaps:
                n = (len(draw) * budget + 99) // 100
                values = [y[draw[ix[:n]]].mean() for ix in indices.values()]
                gaps[budget] += (values[1] - values[0]) / len(batches)
        return list(gaps.values())

    point = difference([np.arange(len(y)) for _, y, _ in batches])
    rng = np.random.default_rng(SEED)
    sims = [difference([rng.integers(len(y), size=len(y)) for _, y, _ in batches]) for _ in range(1000)]
    lo, hi = np.quantile(sims, (.025, .975), axis=0)
    return [{"budget_pct": k, "text_minus_base_precision": v, "low": l, "high": h}
            for k, v, l, h in zip((1, 5, 10, 20, 30), point, lo, hi, strict=True)]


def cv(data, stage, code):
    rows, subgroup = [], []
    all_ids = np.arange(len(data.ids))
    oof = defaultdict(lambda: np.full(len(all_ids), np.nan))
    all_scores = np.array([sample.history.ratings for sample in data.samples])
    lower = (all_scores <= 2).sum(axis=1) <= 2
    for fold, (train, test) in enumerate(stratified(data.y, all_ids, SEED, 5), 1):
        scores, stack_ms = scores_for(data, train, test, SEED)
        for model, p in scores.items():
            oof[model][test] = p
            rows.append({"fold": fold, "model": model, "fit": len(train), "test": len(test),
                         "ap": average_precision_score(data.y[test], p), "stack_ms": stack_ms})
        print(f"Matched random five-fold control {fold}", flush=True)
    for model, p in oof.items():
        rows.append({"fold": "pooled", "model": model, "fit": "", "test": len(data.y),
                     "ap": average_precision_score(data.y, p), "stack_ms": ""})
    csv_out(stage / "random_five.csv", rows)
    folded = load_folds(code / "runs/experiment_01/folds.csv", data.samples)
    membership = np.array([folded[pid] for pid in data.ids])
    for fold in range(1, 11):
        fit, test = np.flatnonzero(membership != fold), np.flatnonzero(membership == fold)
        maps, _, _, _ = matrices(data, fit, test, SEED)
        x, z = maps["text"]
        included = lower[test]
        normal = score_model(fit_model(data.y[fit], x), z[included])
        specialist = score_model(fit_model(data.y[fit][lower[fit]], x[lower[fit]]), z[included])
        for pid, y, p, q in zip(data.ids[test][included], data.y[test][included], normal, specialist, strict=True):
            subgroup.append({"parent_asin": pid, "label": int(y), "general": p, "specialist": q})
        print(f"Low-count Logistic specialist fold {fold}", flush=True)
    y, p, q = (np.array([float(row[key]) for row in subgroup]) for key in ("label", "general", "specialist"))
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(1000):
        draw = rng.integers(len(y), size=len(y))
        diffs.append(average_precision_score(y[draw], q[draw]) - average_precision_score(y[draw], p[draw]))
    lo, hi = np.quantile(diffs, (.025, .975))
    csv_out(stage / "specialist.csv", subgroup)
    write_json(stage / "specialist_summary.json", {"n": len(y), "general_ap": average_precision_score(y, p),
               "specialist_ap": average_precision_score(y, q), "delta_low": lo, "delta_high": hi})
    coefficients = {r["feature"]: float(r["coefficient"]) for r in read_rows(code / "runs/study_v3/coefficients.csv")}
    results = []
    for name in ("reviews_since_low", "recent3_mean"):
        col = NAMES.index(name)
        x = data.context[:, [col]]
        standalone = fit_model(data.y, x).named_steps["logisticregression"].coef_[0, 0]
        rho = np.corrcoef(x.ravel(), data.base[:, 0])[0, 1]
        results.append({"feature": name, "standalone_coef": standalone,
                        "archived_adjusted_coef": coefficients[name], "correlation_mean_rating": rho})
    csv_out(stage / "coefficient_signs.csv", results)
    csv_out(stage / "capacity_ci.csv", capacity(code))


def restore_histories(raw, config, eligible):
    field = config["timestamp_field"]
    multiplier = 1000 if config["timestamp_unit"] == "s" else 1
    lower, upper = (utc_ms(config[key]) for key in ("timestamp_min_utc", "timestamp_max_exclusive_utc"))
    paths = {pid: {} for pid in eligible}
    opener = gzip.open if raw.name.endswith(".gz") else open
    with opener(raw, "rt", encoding="utf-8-sig") as stream:
        for line in stream:
            try:
                row = parse_json(line)
                if not isinstance(row, dict) or clean_id(row.get("parent_asin")) not in paths:
                    continue
            except (ValueError, RecursionError):
                continue
            event, _ = normalize_review(row, field, multiplier, lower, upper)
            if event:
                pid, stamp, asin, uid, rating = event
                paths[pid].setdefault(event, {"parent_asin": pid, "timestamp": stamp, "asin": asin, "user_id": uid,
                                             "rating": rating, "title": row.get("title"), "text": row.get("text"),
                                             "verified_purchase": row.get("verified_purchase")})
    for pid, events in paths.items():
        reviews = [events[key] for key in sorted(events)]
        if (len(reviews) != 10 + eligible[pid][0] or
            any(a["timestamp"] == b["timestamp"] for a, b in pairwise(reviews[:11])) or
            sum(r["rating"] <= 2 for r in reviews[10:]) != eligible[pid][1]):
            raise ValueError(f"Shadow history differs from the prepared cohort: {pid}")
        yield pid, reviews[:10]


def shadow_groups(scores):
    zero = sorted((row for row in scores if row["observed"] == 0), key=lambda row: (-row["p_risk"], row["parent_asin"]))
    summaries = []
    for exposure in range(1, 5):
        group = [row for row in scores if row["observed"] == exposure]
        y = np.array([row["confirmed_low"] >= 2 for row in group])
        summaries.append({"exposure": exposure, "n": len(group), "confirmed": int(y.sum()),
                          "auc": roc_auc_score(y, [row["p_risk"] for row in group]) if y.any() and not y.all() else None})
    return zero, summaries


def shadow(code, raw, bundle, stage):
    revision, study = (code / "data" / name for name in ("revision_workspace", "study_workspace"))
    product_data = code / "data/prepared"
    source_sha = read_json(product_data / "source_manifest.json")["raw_sha256"]
    if sha256_file(raw) != source_sha:
        raise ValueError("Shadow data does not match the pinned snapshot")
    unfinished = {r["parent_asin"]: r for r in read_rows(revision / "unlabeled.csv")}
    partial = {r["parent_asin"]: (int(r["observed"]), int(r["low"])) for r in read_rows(study / "partial_outcomes.csv")}
    model = Predictor(bundle)
    timings, scores, features_incomplete = [], [], []
    samples = read_products(product_data / "products.csv.gz")
    complete = np.array([base_features(r.history) for r in samples])
    # Fit one numeric reference on complete records for a descriptive score comparison.
    base_ref = fit_model(np.array([int(r.label == "RISK") for r in samples]), complete)
    complete_prob = score_model(base_ref, complete)
    finished_ids = {r.parent_asin for r in samples}
    if finished_ids.intersection(unfinished):
        raise ValueError("Shadow cohort overlaps complete products")
    configuration = load_config(code / "config.appliances.json")
    eligible = {pid: partial.get(pid, (0, 0)) for pid in unfinished}
    for pid, history in restore_histories(raw, configuration, eligible):
        _, history_numeric, _, _ = encode_input(history)
        observed, low = eligible[pid]
        started = perf_counter()
        _, p = model.score(history)
        timings.append((perf_counter() - started) * 1000)
        features = base_features(history_numeric)
        np.testing.assert_allclose(features[5], float(unfinished[pid]["span_days"]), atol=1e-10)
        scores.append({"parent_asin": pid, "observed": observed, "confirmed_low": low,
                       "span_days": features[5], "p_risk": p, "at_cost_cutoff": p >= CUTOFF})
        features_incomplete.append(features)
    partial_rank, summaries = shadow_groups(scores)
    csv_out(stage / "shadow_scores.csv", scores)
    write_json(stage / "shadow.json", {"raw_sha256": source_sha, "scored": len(scores), "zero_followup": len(partial_rank),
               "zero_followup_cost_alerts": sum(r["at_cost_cutoff"] for r in partial_rank), "top_10": partial_rank[:10],
               "matched_exposures": summaries, "incomplete_median_span_days": float(np.median([r["span_days"] for r in scores])),
               "complete_median_span_days": float(np.median(complete[:, 5])),
               "incomplete_median_numeric_probability": float(np.median(score_model(base_ref, np.asarray(features_incomplete)))),
               "complete_median_numeric_probability": float(np.median(complete_prob)),
               "median_warm_ms": float(np.median(timings)), "p95_warm_ms": float(np.quantile(timings, .95)),
               "bundle_metadata_sha256": sha256_file(bundle / "metadata.json")})


def verify_checks(code, stage, name):
    manifest = read_json(stage / "manifest.json")
    inputs = {"data/prepared/products.csv.gz", "runs/experiment_01/folds.csv"}
    if name == "cv":
        inputs |= {"runs/study_cv/predictions.csv", "runs/study_v3/coefficients.csv"}
    if name == "shadow":
        inputs.add("runs/study_v5/deployment/metadata.json")
    if name == "pairs":
        inputs.add("runs/study_v5/test.csv")
    files = (*FILES[name], "specialist.csv", "specialist_summary.json") if name == "cv" else FILES[name]
    if manifest["analysis"] != name:
        raise ValueError("Diagnostic manifest mismatch")
    require_hashes(code, manifest["inputs"], inputs)
    require_hashes(stage, manifest["files"], files)
    if name == "shadow":
        summary = read_json(stage / "shadow.json")
        scores = [{"parent_asin": row["parent_asin"], "observed": int(row["observed"]),
                   "confirmed_low": int(row["confirmed_low"]), "span_days": float(row["span_days"]),
                   "p_risk": float(row["p_risk"]), "at_cost_cutoff": row["at_cost_cutoff"] == "True"}
                  for row in read_rows(stage / "shadow_scores.csv")]
        if len({r["parent_asin"] for r in scores}) != len(scores) or any(
                not 0 <= r["confirmed_low"] <= r["observed"] <= 4 or not 0 <= r["p_risk"] <= 1
                or r["at_cost_cutoff"] != (r["p_risk"] >= CUTOFF) for r in scores):
            raise ValueError("Invalid shadow score rows")
        zero, groups = shadow_groups(scores)
        if (summary["scored"], summary["zero_followup"], summary["zero_followup_cost_alerts"],
                summary["top_10"], summary["matched_exposures"]) != (
                len(scores), len(zero), sum(r["at_cost_cutoff"] for r in zero), zero[:10], groups):
            raise ValueError("Shadow summary differs from reconstructed outcomes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=SETTINGS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/Appliances.jsonl")
    args = parser.parse_args()
    started = perf_counter()
    with staged_output(args.out.resolve()) as stage, threadpool_limits(limits=2):
        inputs = {"data/prepared/products.csv.gz", "runs/experiment_01/folds.csv"}
        files = FILES[args.analysis]
        if args.analysis == "shadow":
            shadow(ROOT, args.raw, ROOT / "runs/study_v5/deployment", stage)
            inputs.add("runs/study_v5/deployment/metadata.json")
        elif args.analysis == "pairs":
            csv_out(stage / "lean.csv", lean_intervals(ROOT))
            inputs.add("runs/study_v5/test.csv")
        else:
            data = load_study(ROOT / "data/prepared", ROOT / "data/revision_workspace", ROOT / "data/study_workspace")
            if args.analysis == "cv":
                cv(data, stage, ROOT)
                inputs |= {"runs/study_cv/predictions.csv", "runs/study_v3/coefficients.csv"}
                files = (*files, "specialist.csv", "specialist_summary.json")
            else:
                learning(data, stage)
        write_json(stage / "manifest.json", {"analysis": args.analysis, "seconds": perf_counter() - started,
                   "inputs": {name: sha256_file(ROOT / name) for name in sorted(inputs)},
                   "files": {name: sha256_file(stage / name) for name in files}})
        verify_checks(ROOT, stage, args.analysis)

