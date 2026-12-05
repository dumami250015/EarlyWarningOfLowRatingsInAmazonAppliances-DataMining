"""Chronological and product-family proxy validation for the deployed Logistic architecture."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from config import utc_ms
from data_io import staged_output, write_json
from revision_data import DAY
from revision_experiment import ROOT, csv_out, measure
from study_experiment import alert_row, cost_threshold, logistic, matrices
from study_features import catalog_oof, load_study
from study_transfer import bootstrap
from study_v3 import probability


def before(year):
    return utc_ms(f"{year}-01-01T00:00:00Z")


def model_pair(data, train, test):
    maps, _, pairs, _ = matrices(data, train, test, 42)
    base, text = (probability(data.y[train], *maps[name]) for name in ("base", "text"))
    return {"log_base": base, "log_text": text}, maps["text"], pairs


def test_rows(data, train, test, scores, window, kind, fixed, measurements, comparisons, reliability):
    y = data.y[test]
    for name, score in scores.items():
        measurements.append({"window": window, "kind": kind, "model": name, "train": len(train), "test": len(test),
                             **measure(y, score, data.ids[test]), "frozen_threshold": fixed,
                             **{f"frozen_{k}": v for k, v in alert_row(y, score >= fixed, 3).items()}})
    for name in scores.keys() - {"log_base"}:
        baseline = "log_base" if name == "log_text" else "log_text"
        low, high = bootstrap(y, scores[name], scores[baseline])
        comparisons.append({"window": window, "kind": kind, "candidate": name, "reference": baseline,
                            "delta_ap": average_precision_score(y, scores[name])-average_precision_score(y, scores[baseline]),
                            "lower": low, "upper": high})
    observed, predicted = calibration_curve(y, scores["log_text"], n_bins=7, strategy="quantile")
    reliability.extend({"window": window, "kind": kind, "mean_score": p, "observed": q}
                       for p, q in zip(predicted, observed, strict=True))


def grouped_interval(y, a, b, groups):
    rng = np.random.default_rng(42)
    keys = np.unique(groups)
    by_group = [np.flatnonzero(groups == k) for k in keys]
    deltas = []
    for group_sample in rng.integers(len(keys), size=(500, len(keys))):
        ix = np.concatenate([by_group[k] for k in group_sample])
        deltas.append(average_precision_score(y[ix], a[ix])-average_precision_score(y[ix], b[ix]))
    return np.quantile(deltas, (.025, .975)).tolist()


def run(data, stage):
    timer = perf_counter()
    start = np.array([int(row["t10_ms"]) for row in data.outcomes])
    end = np.array([int(row["t15_ms"]) for row in data.outcomes])
    calibration_start = before(2017)
    pretrain = np.flatnonzero(end < calibration_start)
    calibrate = np.flatnonzero((start >= calibration_start) & (end < before(2018)))
    preliminary, _, _ = model_pair(data, pretrain, calibrate)
    fixed = cost_threshold(data.y[calibrate], preliminary["log_text"], 3)
    calendar, contrast, reliab, grouped = [], [], [], []
    for year in range(2018, 2023):
        date = before(year)
        train, test = np.flatnonzero(end < date), np.flatnonzero(start >= date)
        scores, (x, z), pairs = model_pair(data, train, test)
        if year == 2021:
            weights = np.exp(-np.log(2) * (date-end[train])/(730*DAY))
            scores["log_decay"] = logistic(.5).fit(x, data.y[train], logisticregression__sample_weight=weights).predict_proba(z)[:, 1]
            scores["log_with_time"] = probability(data.y[train], np.column_stack((x, start[train]/DAY)),
                                                   np.column_stack((z, start[test]/DAY)))
            if data.manifest["catalog_matches"]:
                a, b = catalog_oof(data, train, test, pairs)
                scores["log_catalog"] = probability(data.y[train], np.column_stack((x, a)), np.column_stack((z, b)))
        test_rows(data, train, test, scores, str(year), "overlapping", fixed, calendar, contrast, reliab)
        if year in (2018, 2020, 2022):
            valid = start[test] < before(year+2) if year < 2022 else np.ones(len(test), dtype=bool)
            tag = f"{year}–{year+1}" if year < 2022 else "2022+"
            test_rows(data, train, test[valid], {k: v[valid] for k, v in scores.items()}, tag, "disjoint",
                      fixed, calendar, contrast, reliab)
        print(f"Logistic forward holdout {year}", flush=True)
    titles = [row[2] or docs[3] for row, docs in zip(data.catalog, data.documents, strict=True)]
    counts = HashingVectorizer(n_features=2**12, ngram_range=(1, 2), stop_words="english").transform(titles)
    groups = MiniBatchKMeans(n_clusters=36, random_state=42, n_init=2, batch_size=512).fit_predict(counts)
    grouped_predictions = {"log_base": np.empty(len(groups)), "log_text": np.empty(len(groups))}
    for fold, (train, test) in enumerate(GroupKFold(5).split(counts, data.y, groups), 1):
        scores, _, _ = model_pair(data, train, test)
        for name, prob in scores.items():
            grouped_predictions[name][test] = prob
            grouped.append({"fold": fold, "model": name, "train": len(train), "test": len(test),
                            "test_groups": len(set(groups[test])), **measure(data.y[test], prob, data.ids[test])})
        print(f"Logistic title-cluster fold {fold}", flush=True)
    interval = grouped_interval(data.y, grouped_predictions["log_text"], grouped_predictions["log_base"], groups)
    for name, rows in (("calendar", calendar), ("intervals", contrast), ("reliability", reliab), ("clusters", grouped)):
        csv_out(stage / f"{name}.csv", rows)
    cluster_sizes = np.bincount(groups, minlength=36)
    write_json(stage / "manifest.json", {"products_sha256": data.manifest["products_sha256"], "frozen_threshold": fixed,
               "calibration_train": len(pretrain), "calibration_holdout": len(calibrate), "cluster_sizes": cluster_sizes.tolist(),
               "group_bootstrap_interval": interval, "group_pooled_delta": average_precision_score(data.y, grouped_predictions["log_text"])
               -average_precision_score(data.y, grouped_predictions["log_base"]), "seconds": perf_counter()-timer})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with staged_output(args.out.resolve()) as stage, threadpool_limits(limits=2):
        run(load_study(ROOT / "data/prepared", ROOT / "data/revision_workspace", ROOT / "data/study_workspace"), stage)
