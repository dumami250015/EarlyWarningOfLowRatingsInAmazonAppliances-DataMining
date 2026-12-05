"""Calendar and product-family proxy holdouts for review text and catalog features."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from config import load_config, utc_ms
from data_io import staged_output, write_json
from revision_data import DAY
from revision_experiment import ROOT, cat, csv_out, fit_and_score, measure
from study_experiment import logistic, matrices
from study_features import catalog_oof, load_study


def bootstrap(y, a, b):
    generator = np.random.default_rng(42)
    changes = []
    for _ in range(500):
        ids = generator.integers(0, len(y), size=len(y))
        if np.unique(y[ids]).size == 2:
            changes.append(average_precision_score(y[ids], a[ids]) - average_precision_score(y[ids], b[ids]))
    return np.quantile(changes, [.025, .975])


def run(data, config, out):
    start = np.array([int(row["t10_ms"]) for row in data.outcomes])
    end = np.array([int(row["t15_ms"]) for row in data.outcomes])
    rows, contrasts, grouped = [], [], []
    with staged_output(out) as stage, threadpool_limits(limits=2):
        for year in range(2018, 2023):
            date = utc_ms(f"{year}-01-01T00:00:00Z")
            train, test = np.flatnonzero(end < date), np.flatnonzero(start >= date)
            maps, _, pairs, _ = matrices(data, train, test, 42)
            y = data.y[test]
            scores = {}
            for name, pair, estimator in (("cat_base", maps["base"], cat(config, 42)),
                                           ("cat_context", maps["context"], cat(config, 42)),
                                           ("cat_text", maps["text"], cat(config, 42)),
                                           ("log_text", maps["text"], logistic(.5))):
                scores[name] = fit_and_score(estimator, pair, data.y[train])[0]
            left, right = maps["text"]
            weights = np.exp(-np.log(2) * (date - end[train]) / (730 * DAY))
            scores["cat_decay"] = cat(config, 42).fit(left, data.y[train], sample_weight=weights).predict_proba(right)[:, 1]
            scores["cat_with_time"] = fit_and_score(cat(config, 42),
                (np.column_stack((left, start[train] / (365.25*DAY))),
                 np.column_stack((right, start[test] / (365.25*DAY)))), data.y[train])[0]
            if data.manifest["catalog_matches"]:
                a, b = catalog_oof(data, train, test, pairs)
                scores["cat_catalog"] = fit_and_score(cat(config, 42),
                    (np.column_stack((left, a)), np.column_stack((right, b))), data.y[train])[0]
            for name, p in scores.items():
                rows.append({"year": year, "model": name, "train": len(train), "test": len(test),
                             "crossing": len(data.ids)-len(train)-len(test), **measure(y, p, data.ids[test])})
            for candidate, reference in (("cat_text", "cat_base"), ("cat_text", "cat_context"), ("cat_catalog", "cat_text"),
                                          ("cat_decay", "cat_text"), ("cat_with_time", "cat_text")):
                if candidate in scores:
                    lower, upper = bootstrap(y, scores[candidate], scores[reference])
                    contrasts.append({"year": year, "candidate": candidate, "reference": reference,
                                      "lower": float(lower), "upper": float(upper)})
            print(f"Forward test {year}: {len(train)} train, {len(test)} test", flush=True)
        titles = [row[2] or docs[3] for row, docs in zip(data.catalog, data.documents, strict=True)]
        counts = HashingVectorizer(n_features=2**12, ngram_range=(1, 2), stop_words="english").transform(titles)
        groups = MiniBatchKMeans(n_clusters=36, random_state=42, n_init=2, batch_size=512).fit_predict(counts)
        for fold, (train, test) in enumerate(GroupKFold(5).split(counts, data.y, groups), 1):
            assert not set(groups[train]) & set(groups[test])
            maps, _, pairs, _ = matrices(data, train, test, 42)
            for name, pair in maps.items():
                p = fit_and_score(cat(config, 42), pair, data.y[train])[0]
                grouped.append({"fold": fold, "model": f"cat_{name}", "train": len(train), "test": len(test),
                                "train_groups": len(set(groups[train])), "test_groups": len(set(groups[test])),
                                **measure(data.y[test], p, data.ids[test])})
            print(f"Title cluster holdout {fold}", flush=True)
        csv_out(stage / "calendar.csv", rows)
        csv_out(stage / "calendar_intervals.csv", contrasts)
        csv_out(stage / "title_clusters.csv", grouped)
        write_json(stage / "manifest.json", {"date_years": list(range(2018, 2023)), "title_groups": 36,
                                              "group_folds": 5, "products_sha256": data.manifest["products_sha256"]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    p.add_argument("--revision", type=Path, default=ROOT / "data/revision_workspace")
    p.add_argument("--workspace", type=Path, default=ROOT / "data/study_workspace")
    p.add_argument("--config", type=Path, default=ROOT / "config.appliances.json")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(load_study(args.prepared, args.revision, args.workspace), load_config(args.config), args.out.resolve())
