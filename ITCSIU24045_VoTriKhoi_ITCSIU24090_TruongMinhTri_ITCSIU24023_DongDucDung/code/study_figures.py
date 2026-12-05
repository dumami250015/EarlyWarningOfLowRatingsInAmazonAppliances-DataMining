"""Report figures for the matched-feature study."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from data_io import read_json, read_products, staged_output, write_json
from evaluation import load_folds
from features import make_matrix
from revision_experiment import ROOT, read_rows

DISPLAY = {"j48": "J48", "log_base": "Logistic base", "cat_base": "CatBoost base",
           "cat_context": "CatBoost context", "log_text": "Logistic text", "cat_text": "CatBoost text",
           "blend": "Rank blend"}
FOCAL = tuple(DISPLAY)


def read_prediction_measures(path):
    grouped = defaultdict(list)
    for row in read_rows(path):
        if row["model"] in FOCAL:
            grouped[row["model"]].append((int(row["label"]), float(row["score"]), row["parent_asin"]))
    return grouped


def audit_predictions(prepared, reference, cv):
    samples = read_products(prepared / "products.csv.gz")
    truth = {sample.parent_asin: int(sample.label == "RISK") for sample in samples}
    partition = load_folds(reference / "folds.csv", samples)
    scores = defaultdict(list)
    coverage = defaultdict(set)
    for row in read_rows(cv / "predictions.csv"):
        pid, model, fold = row["parent_asin"], row["model"], int(row["fold"])
        y, p = int(row["label"]), float(row["score"])
        if pid in coverage[model] or truth[pid] != y or partition[pid] != fold or not 0 <= p <= 1:
            raise ValueError(f"Invalid held-out prediction: {model}/{pid}")
        coverage[model].add(pid)
        scores[model, fold].append((y, p))
    if not coverage or any(ids != truth.keys() for ids in coverage.values()):
        raise ValueError("Incomplete per-model product predictions")
    rows = read_rows(cv / "metrics.csv")
    first = [r for r in rows if r["repeat"] == "1"]
    if len(scores) != len(first):
        raise ValueError("Metrics and held-out fold keys differ")
    for row in first:
        y, p = zip(*scores[row["model"], int(row["fold"])], strict=True)
        np.testing.assert_allclose([average_precision_score(y, p), roc_auc_score(y, p)],
                                   [float(row["ap_risk"]), float(row["roc_auc"])], atol=1e-12)
    for model in FOCAL[1:]:
        pairs = {(row["repeat"], row["fold"]) for row in rows if row["model"] == model}
        if len(pairs) != 30:
            raise ValueError(f"Repeated comparison is incomplete for {model}")
    return {"products": len(samples), "fold_model_metrics_rebuilt": len(scores), "models": sorted(coverage),
            "paired_repeats_complete": True}


def save(fig, path):
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def wilson(k, n):
    z = 1.95996398454
    p = k / n
    midpoint = (p + z*z/(2*n)) / (1+z*z/n)
    margin = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return midpoint-margin, midpoint+margin


def eda_figures(prepared, revision, stage):
    samples = read_products(prepared / "products.csv.gz")
    features = make_matrix(x.history for x in samples)
    truth = np.array([x.label == "RISK" for x in samples])
    times = [datetime.fromtimestamp(sample.history.timestamps_ms[-1] / 1000, timezone.utc).year for sample in samples]
    review = read_json(revision / "profile.json")["clean_reviews_by_year_and_rating"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.1, 2.35), layout="constrained")
    ratings = [sum(count for _, stars, count in review if stars == i) for i in range(1, 6)]
    a.bar(range(1, 6), np.array(ratings) / 1_000_000, color="#315577")
    a.set(xlabel="Stars", ylabel="Clean reviews (millions)", xticks=range(1, 6))
    y = np.array(times)
    years = [t for t in sorted(set(times)) if (y == t).sum() >= 20]
    b.plot(years, [truth[y == t].mean() for t in years], "o-", color="#9d472e")
    b.set(xlabel="Year of review 10 (n ≥ 20)", ylabel="Observed RISK")
    b.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, stage / "data.png")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.1, 2.8), gridspec_kw={"width_ratios": [1, 1.23]}, layout="constrained")
    low = np.minimum(4, np.rint(features[:, 1] * 10).astype(int))
    for i in range(5):
        mask = low == i
        n, k = int(mask.sum()), int(truth[mask].sum())
        lo, hi = wilson(k, n)
        a.errorbar(i, k/n, yerr=[[k/n-lo], [hi-k/n]], fmt="o", capsize=3, color="#315577")
    a.set(xlabel="Historical low ratings", ylabel="Observed RISK", xticks=range(5), xticklabels=["0", "1", "2", "3", "4+"])
    a.yaxis.set_major_formatter(PercentFormatter(1))
    correlation = np.corrcoef(features.T)
    img = b.imshow(correlation, cmap="RdBu_r", vmin=-1, vmax=1)
    names = ("Mean", "Low", "Mid", "High", "Last", "Span")
    b.set_xticks(range(6), names, rotation=40)
    b.set_yticks(range(6), names)
    for row in range(6):
        for col in range(6):
            value = correlation[row, col]
            b.text(col, row, f"{value:.2f}", ha="center", va="center", size=7.5,
                   color="white" if abs(value) > .60 else "black")
    fig.colorbar(img, ax=b, shrink=.77, label="Pearson r")
    save(fig, stage / "slices_and_correlation.png")


def performance(cv, stage):
    rows = read_rows(cv / "metrics.csv")
    fig, a = plt.subplots(figsize=(6.1, 2.65), layout="constrained")
    for i, model in enumerate(FOCAL[1:]):
        selected = [row for row in rows if row["model"] == model]
        scores = np.array([float(row["ap_risk"]) for row in selected])
        center = scores.mean()
        margin = student_t.ppf(.975, len(scores)-1) * scores.std(ddof=1) * sqrt(
            1/len(scores) + np.mean([int(row["n_test"])/int(row["n_train"]) for row in selected]))
        a.errorbar(center, i, xerr=margin, fmt="o", capsize=3, color="#315577")
        a.annotate(f"{center:.3f}", (center+margin, i), xytext=(4, 0), textcoords="offset points", va="center", size=8)
    a.set(xlabel="Mean AP across 30 folds (corrected 95% intervals)", xlim=(.47, .58),
          yticks=range(len(FOCAL)-1), yticklabels=[DISPLAY[name] for name in FOCAL[1:]])
    a.invert_yaxis()
    a.grid(axis="x", alpha=.24)
    save(fig, stage / "ap_intervals.png")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.1, 3.05), layout="constrained")
    records = read_prediction_measures(cv / "predictions.csv")
    for model in ("j48", "log_base", "cat_base", "cat_context", "log_text", "cat_text"):
        observations = records[model]
        y, p = (np.array(values) for values in zip(*(row[:2] for row in observations), strict=True))
        pr, rec, _ = precision_recall_curve(y, p)
        a.plot(rec, pr, label=DISPLAY[model], lw=.9)
        order = np.lexsort((np.array([row[2] for row in observations]), -p))
        b.plot(np.r_[0, np.arange(1, len(y)+1)/len(y)], np.r_[0, np.cumsum(y[order])/y.sum()],
               label=DISPLAY[model], lw=.9)
    a.set(title="Precision–recall", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    b.set(title="Cumulative gain", xlabel="Fraction reviewed", ylabel="Fraction of risks found", xlim=(0, 1), ylim=(0, 1.02))
    b.plot([0, 1], [0, 1], "--", lw=.8, color=".5")
    a.legend(fontsize=7.5, loc="upper right")
    save(fig, stage / "ranking.png")
    outcomes = read_rows(cv / "cost.csv")
    fig, a = plt.subplots(figsize=(6.1, 2.45), layout="constrained")
    for model in ("log_base", "cat_base", "cat_context", "log_text", "cat_text"):
        model_rows = [row for row in outcomes if row["model"] == model]
        ratios = sorted({int(row["ratio"]) for row in model_rows})
        cost = [np.mean([float(row["cost"]) for row in model_rows if int(row["ratio"]) == ratio]) for ratio in ratios]
        a.plot(ratios, cost, "o-", label=DISPLAY[model], lw=1.2)
    sample = [row for row in outcomes if row["model"] == "cat_text"]
    for baseline, label in (("none_cost", "No alerts"), ("all_cost", "Alert all"), ("random_cost", "Random, matched budget")):
        a.plot(ratios, [np.mean([float(row[baseline]) for row in sample if int(row["ratio"]) == r]) for r in ratios],
               "--", lw=.9, label=label)
    a.set(xlabel="Cost ratio (miss : false alert)", ylabel="Mean cost per product", xticks=ratios)
    a.legend(fontsize=7, ncol=2)
    save(fig, stage / "cost.png")
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.35), layout="constrained")
    for ax, feature, title in zip(axes, ("low_ratio", "all"), ("Historical low share", "Full-document text score"), strict=True):
        rows = [r for r in read_rows(cv / "explanations.csv") if r["feature"] == feature and r["statistic"] == "partial_dependence"]
        for fold in sorted({r["fold"] for r in rows}):
            values = [r for r in rows if r["fold"] == fold]
            ax.plot([float(r["at"]) for r in values], [float(r["value"]) for r in values], alpha=.28, color="#315577")
        ax.set(xlabel=title, ylabel="Mean fitted RISK score")
    save(fig, stage / "dependence.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--revision", type=Path, default=ROOT / "data/revision_workspace")
    parser.add_argument("--cv", type=Path, default=ROOT / "runs/study_cv")
    parser.add_argument("--reference", type=Path, default=ROOT / "runs/experiment_01")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "serif", "font.size": 10.5})
    with staged_output(args.out.resolve()) as stage:
        write_json(stage / "prediction_audit.json", audit_predictions(args.prepared, args.reference, args.cv))
        eda_figures(args.prepared, args.revision, stage)
        performance(args.cv, stage)
