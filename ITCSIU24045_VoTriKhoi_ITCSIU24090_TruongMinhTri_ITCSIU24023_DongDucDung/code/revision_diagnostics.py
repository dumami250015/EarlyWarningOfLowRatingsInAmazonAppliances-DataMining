"""Analyze decision outcomes, chronological shift and uncertainty in the revision."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve

from config import load_config, utc_ms
from data_io import read_json, read_products, staged_output, write_json
from evaluation import load_folds
from features import BASE_FEATURE_NAMES
from revision_data import DAY, HISTORY_NAMES
from revision_experiment import (ROOT, assembled, cat, csv_out, fit_and_score, load_data, measure, read_rows,
                                 thresholds_from_oof)
from prefixspan import contains_pattern


def temporal_splits(data, config, out):
    start = np.array([int(row["t10_ms"]) for row in data.outcomes])
    end = np.array([int(row["t15_ms"]) for row in data.outcomes])
    scores = []
    diagnostics = []
    for year in (2019, 2020, 2021):
        cutoff = utc_ms(f"{year}-01-01T00:00:00Z")
        train, test = np.flatnonzero(end < cutoff), np.flatnonzero(start >= cutoff)
        y = data.y[test]
        matrices, _ = assembled(data, train, test, 42)
        base_scores, _, _ = fit_and_score(cat(config, 42), matrices["cat_base"][:2], data.y[train])
        full_scores, _, _ = fit_and_score(cat(config, 42), matrices["cat_full"][:2], data.y[train])
        earlier_cutoff = np.sort(start[train])[int(.8 * len(train))]
        fit = train[end[train] < earlier_cutoff]
        validation = train[start[train] >= earlier_cutoff]
        inner, _ = assembled(data, fit, validation, 42)
        val_scores, _, _ = fit_and_score(cat(config, 42), inner["cat_full"][:2], data.y[fit])
        calibrated, f2, _ = thresholds_from_oof(data.y[validation], val_scores, full_scores)
        bootstrap = []
        rng = np.random.default_rng(42)
        for _ in range(500):
            idx = rng.integers(0, len(test), len(test))
            if len(np.unique(y[idx])) == 2:
                bootstrap.append(average_precision_score(y[idx], full_scores[idx])
                                 - average_precision_score(y[idx], base_scores[idx]))
        lower, upper = np.quantile(bootstrap, [.025, .975])
        diagnostics.append({"cutoff_year": year, "train": len(train), "test": len(test),
                            "crossing": len(data.y) - len(train) - len(test),
                            "inner_train": len(fit), "inner_validation": len(validation),
                            "delta_ci_low": float(lower), "delta_ci_high": float(upper)})
        for model, predictions, threshold in (("cat_base", base_scores, .5),
                                              ("cat_full", full_scores, .5),
                                              ("cat_full_f2", calibrated, f2)):
            scores.append({"cutoff_year": year, "model": model,
                           **measure(y, predictions, data.ids[test], threshold)})
        print(f"Calendar cutoff {year}", flush=True)
    csv_out(out / "calendar_metrics.csv", scores)
    csv_out(out / "calendar_splits.csv", diagnostics)


def simulation(data):
    rates = data.base[:, 1]
    mean = rates.mean()
    between = max(1e-8, (rates.var() - mean * (1 - mean) / 10) / .9)
    base_strength = max(0.25, mean * (1 - mean) / between - 1)
    rng = np.random.default_rng(42)
    entries = []
    for factor in (.5, 1, 2):
        strength = base_strength * factor
        metrics = []
        for _ in range(40):
            p = rng.beta(mean * strength, (1 - mean) * strength, len(rates))
            oracle = 1 - (1 - p) ** 5 - 5 * p * (1 - p) ** 4
            y = rng.binomial(5, p) >= 2
            metrics.append((average_precision_score(y, oracle), y.mean(), np.mean(oracle[y] >= .5)))
        ap, prevalence, recall = np.mean(metrics, axis=0)
        entries.append({"strength": float(strength), "latent_mean": float(mean), "oracle_ap": float(ap),
                        "oracle_ap_sd": float(np.std(np.array(metrics)[:, 0], ddof=1)),
                        "prevalence": float(prevalence), "oracle_recall_at_half": float(recall)})
    return entries


def cohort_diagnostics(data, workspace, config, out):
    unlabeled = read_rows(workspace / "unlabeled.csv")
    cohort = np.array([[float(row[name]) for name in (*BASE_FEATURE_NAMES, *HISTORY_NAMES)] for row in unlabeled])
    model = cat(config, 42).fit(data.history, data.y)
    labeled_scores = model.predict_proba(data.history)[:, 1]
    unknown_scores = model.predict_proba(cohort)[:, 1]
    table = []
    for name, reference, unknown in zip((*BASE_FEATURE_NAMES, "score_fit_on_labeled"),
                                        (*data.base.T, labeled_scores), (*cohort[:, :6].T, unknown_scores), strict=True):
        table.append({"measure": name, "labeled_median": float(np.median(reference)),
                      "unlabeled_median": float(np.median(unknown)),
                      "labeled_p90": float(np.quantile(reference, .9)),
                      "unlabeled_p90": float(np.quantile(unknown, .9))})
    csv_out(out / "unlabeled_shift.csv", table)
    csv_out(out / "unlabeled_scores.csv",
            [{"parent_asin": row["parent_asin"], "score": float(score)}
             for row, score in zip(unlabeled, unknown_scores, strict=True)])
    start = np.array([int(row["t10_ms"]) for row in data.outcomes])
    end = np.array([int(row["t15_ms"]) for row in data.outcomes])
    elapsed = (end - start) / DAY
    years = np.array([datetime.fromtimestamp(int(ts) / 1000, tz=timezone.utc).year for ts in start])
    exposure = []
    quartile = np.searchsorted(np.quantile(elapsed, [.25, .5, .75]), elapsed)
    for index in range(4):
        selected = quartile == index
        exposure.append({"quartile": index + 1, "n": int(selected.sum()), "risk_share": float(data.y[selected].mean()),
                         "min_days": float(elapsed[selected].min()), "max_days": float(elapsed[selected].max())})
    by_year = [{"year": int(year), "n": int((years == year).sum()), "risk_share": float(data.y[years == year].mean())}
               for year in np.unique(years)]
    csv_out(out / "outcome_delay_quartiles.csv", exposure)
    csv_out(out / "yearly_eligible_prevalence.csv", by_year)
    csv_out(out / "oracle_simulation.csv", simulation(data))
    profile = read_json(workspace / "profile.json")
    longest = int(np.argmax(data.base[:, -1]))
    write_json(out / "cohort_profile.json", {"n_labeled": len(data.ids), "n_unlabeled": len(unlabeled),
                                            "products_sha256": profile["products_sha256"],
                                            "outcome_delay_days_median": float(np.median(elapsed)),
                                            "outcome_delay_days_p90": float(np.quantile(elapsed, .9)),
                                            "max_history_span_days": float(data.base[longest, -1])})
    return profile, elapsed, by_year


def figures(data, profile, elapsed, by_year, predictions, out):
    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.9), layout="constrained")
    axes = axes.ravel()
    yearly = defaultdict(lambda: np.zeros(5))
    for year, rating, count in profile["clean_reviews_by_year_and_rating"]:
        yearly[int(year)][rating - 1] = count
    years = sorted(yearly)
    ratings = np.array([yearly[year] for year in years]).T
    axes[0].bar(range(1, 6), ratings.sum(axis=1))
    axes[0].set(title="(a) Clean ratings", xlabel="Stars", ylabel="Reviews")
    axes[1].stackplot(years, ratings, labels=["1 star", "2", "3", "4", "5"])
    axes[1].set(title="(b) Volume and ratings by year", xlabel="Year", ylabel="Reviews")
    axes[1].legend(loc="upper left", fontsize=6)
    for target, label in ((0, "NORMAL"), (1, "RISK")):
        axes[2].hist(np.log1p(data.base[data.y == target, -1]), bins=22, density=True,
                     alpha=.6, label=label)
    axes[2].set(title="(c) Historical review span", xlabel="log(1 + days)", ylabel="Density")
    axes[2].legend(fontsize=7)
    axes[3].hist(np.log1p(elapsed), bins=25)
    axes[3].set(title="(d) Time to observe outcome", xlabel="log(1 + days)", ylabel="Products")
    valid = [row for row in by_year if row["n"] >= 20]
    axes[4].plot([row["year"] for row in valid], [row["risk_share"] for row in valid], marker=".")
    axes[4].set(title="(e) Risk by year of review 10", xlabel="Year (n ≥ 20)", ylabel="RISK share")
    axes[5].imshow(np.corrcoef(data.base.T), vmin=-1, vmax=1, cmap="coolwarm")
    axes[5].set_title("(f) Base feature correlations")
    tick = ("Mean", "Low", "Mid", "High", "Last", "Span")
    axes[5].set_xticks(range(6), tick, rotation=40)
    axes[5].set_yticks(range(6), tick)
    fig.savefig(out / "eda.png", dpi=210)
    plt.close(fig)
    fig, grid = plt.subplots(2, 4, figsize=(10, 4.7), layout="constrained")
    axes = grid.ravel()
    for column, ax in enumerate(axes[:6]):
        column_data = data.base[:, column]
        if column == 5:
            column_data = np.log1p(column_data)
        ax.boxplot([column_data[data.y == 0], column_data[data.y == 1]], widths=.45, showfliers=False)
        ax.set_xticks((1, 2), ("NORMAL", "RISK"))
        ax.set_title(BASE_FEATURE_NAMES[column] if column < 5 else "log(1 + span_days)")
    group = np.minimum(4, np.rint(data.base[:, 1] * 10).astype(int))
    axes[6].bar(("0", "1", "2", "3", "4+"), [data.y[group == k].mean() for k in range(5)])
    axes[6].set(title="Risk by history", xlabel="Historical low ratings", ylabel="RISK share")
    y_counts = np.bincount(data.y)
    bars = axes[7].bar(("NORMAL", "RISK"), y_counts)
    axes[7].bar_label(bars, labels=[f"{value / len(data.y):.1%}" for value in y_counts], padding=3)
    axes[7].set(title="Eligible label balance", ylabel="Products", ylim=(0, y_counts.max() * 1.18))
    fig.savefig(out / "cohort_distributions.png", dpi=210)
    plt.close(fig)
    fig, (pr, cal, gain) = plt.subplots(1, 3, figsize=(10, 3.25), layout="constrained")
    for name in ("j48", "cat_base", "cat_context", "cat_full", "cat_full_calibrated"):
        rows = predictions[name]
        y, p = np.array([row["y"] for row in rows]), np.array([row["score"] for row in rows])
        if name != "cat_full_calibrated":
            prec, rec, _ = precision_recall_curve(y, p)
            pr.plot(rec, prec, label=name)
            order = np.lexsort((np.array([row["parent_asin"] for row in rows]), -p))
            gain.plot(np.r_[0, np.arange(1, len(y) + 1) / len(y)], np.r_[0, np.cumsum(y[order]) / y.sum()],
                      label=name)
        if name in ("cat_full", "cat_full_calibrated"):
            observed, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
            cal.plot(predicted, observed, marker="o", label=name)
    pr.axhline(float(data.y.mean()), ls="--", color="grey", label="Prevalence")
    cal.plot([0, 1], [0, 1], ls="--", color="grey")
    gain.plot([0, 1], [0, 1], ls="--", color="grey")
    pr.set(xlabel="Recall", ylabel="Precision", title="(a) Precision-recall")
    cal.set(xlabel="Mean score", ylabel="Observed risk", title="(b) Reliability")
    gain.set(xlabel="Fraction reviewed", ylabel="Fraction of risks found", title="(c) Cumulative gain")
    for axis in (pr, cal, gain):
        axis.legend(fontsize=6)
    fig.savefig(out / "evaluation.png", dpi=230)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 2.55), layout="constrained")
    for name in ("j48", "legacy_catboost", "legacy_catboost_prefixspan", "legacy_xgboost", "legacy_xgboost_prefixspan"):
        rows = predictions[name]
        precision, recall, _ = precision_recall_curve([row["y"] for row in rows], [row["score"] for row in rows])
        ax.plot(recall, precision, label=name.removeprefix("legacy_"))
    ax.axhline(float(data.y.mean()), ls="--", color="grey")
    ax.set(xlabel="Recall", ylabel="Precision")
    ax.legend(fontsize=8)
    fig.savefig(out / "legacy_precision_recall.png", dpi=230)
    plt.close(fig)


def comparison_plot(run, out):
    names = {"cat_base": "CatBoost base", "cat_history": "+ history", "cat_context": "+ context",
             "cat_sequence": "+ sequences", "cat_text": "+ text", "cat_full": "+ text & sequences"}
    selected = {row["model"]: row for row in read_rows(run / "summary.csv") if row["repeat"] == "1"}
    fig, ax = plt.subplots(figsize=(6.1, 2.1), layout="constrained")
    ax.plot([float(selected[name]["ap_risk"]) for name in names], list(names.values()), "o", color="#294862")
    ax.invert_yaxis()
    ax.set_xlabel("Mean AP across the original ten folds")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.grid(axis="x", alpha=.25)
    fig.savefig(out / "ablation.png", dpi=230)
    plt.close(fig)


def diagnose_heldout(data, run, reference, out):
    predictions = defaultdict(list)
    outer_fold = load_folds(reference / "folds.csv", data.samples)
    cv_metrics = {(row["model"], int(row["fold"])): row for row in read_rows(run / "metrics.csv") if row["repeat"] == "1"}
    for row in read_rows(run / "predictions.csv"):
        predictions[row["model"]].append({"parent_asin": row["parent_asin"], "fold": int(row["fold"]),
                                          "y": int(row["y"]), "score": float(row["score"]),
                                          "decision": int(row["prediction"])})
    for row in read_rows(reference / "predictions.csv"):
        name = "j48" if row["model"] == "j48" else f"legacy_{row['model']}"
        predictions[name].append({"parent_asin": row["parent_asin"], "fold": int(row["fold_id"]),
                                  "y": int(row["y_true"]), "score": float(row["p_risk"]),
                                  "decision": int(row["y_pred"])})
    ids = {pid: i for i, pid in enumerate(data.ids)}
    group_rows, original_metrics = [], []
    rng = np.random.default_rng(42)
    errors = []
    for name, rows in predictions.items():
        if len(rows) != len(ids) or {row["parent_asin"] for row in rows} != ids.keys():
            raise ValueError(f"{name} has incomplete product coverage")
        for row in rows:
            if row["y"] != data.y[ids[row["parent_asin"]]] or row["fold"] != outer_fold[row["parent_asin"]]:
                raise ValueError("Prediction label or fold does not match the locked cohort")
        if name == "j48" or name.startswith("legacy_"):
            for fold in range(1, 11):
                selected = [row for row in rows if row["fold"] == fold]
                p = np.array([row["score"] for row in selected])
                y = np.array([row["y"] for row in selected])
                product_ids = np.array([row["parent_asin"] for row in selected])
                original_metrics.append({"model": name, "fold": fold, **measure(y, p, product_ids)})
        else:
            for fold in range(1, 11):
                selected = [row for row in rows if row["fold"] == fold]
                expected = cv_metrics[name, fold]
                # XGBoost's native probability array is float32; sklearn's probability
                # metrics can have dtype-dependent rounding and logarithm clipping.
                p = np.array([row["score"] for row in selected],
                             dtype=np.float32 if name == "xgb_monotone" else np.float64)
                y = np.array([row["y"] for row in selected])
                product_ids = np.array([row["parent_asin"] for row in selected])
                threshold = float(expected["threshold"])
                np.testing.assert_array_equal(p >= threshold, [row["decision"] for row in selected])
                for key, value in measure(y, p, product_ids, threshold).items():
                    if not np.isclose(value, float(expected[key]), atol=1e-12, rtol=1e-10):
                        raise ValueError(f"Stored prediction and metric disagree for {name}, fold {fold}, {key}")
        for group in range(5):
            selected = [row for row in rows if min(4, round(data.base[ids[row["parent_asin"]], 1] * 10)) == group]
            y = np.array([row["y"] for row in selected])
            p = np.array([row["score"] for row in selected])
            decision = np.array([row["decision"] for row in selected])
            group_rows.append({"model": name, "low_count_group": str(group) if group < 4 else "4+",
                               "products": len(y), "risk_share": float(y.mean()),
                               "ap": float(average_precision_score(y, p)), "tp": int((y * decision).sum()),
                               "fp": int(((1 - y) * decision).sum()), "fn": int((y * (1 - decision)).sum()),
                               "recall": float(decision[y == 1].mean())})
        if name == "cat_full":
            for kind, truth, decision in (("FN", 1, 0), ("FP", 0, 1)):
                candidates = sorted((r for r in rows if r["y"] == truth and r["decision"] == decision),
                                    key=lambda r: r["parent_asin"])
                for row in rng.choice(candidates, size=min(6, len(candidates)), replace=False):
                    sample = data.samples[ids[row["parent_asin"]]]
                    errors.append({"type": kind, **row, "historical_ratings": " ".join(map(str, sample.history.ratings)),
                                   "future_low_count": sample.future_low_count})
    csv_out(out / "errors_by_history.csv", group_rows)
    csv_out(out / "sample_errors.csv", errors)
    csv_out(out / "legacy_metrics.csv", original_metrics)
    write_json(out / "prediction_audit.json", {"folds": 10, "n_products": len(ids),
                                              "model_ids": list(predictions), "rebuilt_revision_metrics": True})
    return predictions


def legacy_patterns(data, prepared, reference, out):
    fold = load_folds(reference / "folds.csv", read_products(prepared / "products.csv.gz"))
    from prefixspan import encode_ratings
    train = [sample for sample in data.samples if fold[sample.parent_asin] != 1]
    encoded = [encode_ratings(sample.history.ratings) for sample in train]
    y = np.array([sample.label == "RISK" for sample in train])
    document = read_json(reference / "fold_01/patterns.json")
    rows = []
    for row in document["patterns"]:
        flags = np.array([contains_pattern(seq, row["pattern"]) for seq in encoded])
        assert flags.sum() == row["support_count"]
        conditional = y[flags].mean()
        rows.append({"pattern": "".join(row["pattern"]), "support": float(flags.mean()),
                     "risk_given_pattern": float(conditional), "lift": float(conditional / y.mean())})
    csv_out(out / "legacy_patterns_fold_01.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calendar", "diagnostics"))
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--workspace", type=Path, default=ROOT / "data/revision_workspace")
    parser.add_argument("--reference", type=Path, default=ROOT / "runs/experiment_01")
    parser.add_argument("--run", type=Path, default=ROOT / "runs/revision_cv")
    parser.add_argument("--config", type=Path, default=ROOT / "config.appliances.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = load_data(args.prepared / "products.csv.gz", args.workspace)
    config = load_config(args.config)
    with staged_output(args.out.resolve()) as stage:
        if args.mode == "calendar":
            temporal_splits(data, config, stage)
        else:
            profile, elapsed, by_year = cohort_diagnostics(data, args.workspace, config, stage)
            predictions = diagnose_heldout(data, args.run, args.reference, stage)
            legacy_patterns(data, args.prepared, args.reference, stage)
            figures(data, profile, elapsed, by_year, predictions, stage)
            comparison_plot(args.run, stage)
