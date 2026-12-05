"""Verify and consolidate the v3 experiments and build the report figures."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import platform
from statistics import mean

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss

from data_io import read_json, read_products, sha256_file, staged_output, write_json
from revision_experiment import ROOT, csv_out, paired_intervals, read_rows
from study_experiment import slices
from study_features import NAMES, TEXT_NAMES

MAIN = (("cat_text", "log_text"), ("cat_base", "log_base"), ("cat_context", "log_context"),
        ("blend", "log_text"), ("log_text", "log_context"), ("log_text", "log_base"),
        ("log_context", "log_base"), ("cat_context", "cat_base"), ("cat_text", "cat_context"))
WEKA = (("log_text", "weka_selected"), ("log_text", "j48"))


def metrics(path):
    return [{"repeat": int(r["repeat"]), "fold": int(r["fold"]), "model": r["model"],
             "n_train": int(r["n_train"]), "n_test": int(r["n_test"]), "ap_risk": float(r["ap_risk"]),
             **({"seconds": float(r["seconds"]) or ""} if "seconds" in r else {})}
            for r in read_rows(path)]


def family(rows, pairs, name):
    return [{"family": name, **row} for row in paired_intervals(rows, pairs)]


def observations(cv):
    result = defaultdict(list)
    for row in read_rows(cv / "predictions.csv"):
        if row["model"] in ("log_base", "log_text", "cat_text", "j48", "blend"):
            result[row["model"], int(row["fold"])].append((row["parent_asin"], int(row["label"]), float(row["score"])))
    return result


def bootstrap_ops(observed, selected, draws=1000):
    rng = np.random.default_rng(42)
    budget = np.empty((10, draws, 5, 2))
    cost = np.empty((10, draws, 3))
    for fold in range(1, 11):
        ids, truth, p = zip(*observed["log_text", fold], strict=True)
        rank = np.lexsort((ids, -np.array(p)))
        y, s = np.array(truth)[rank], np.array(p)[rank]
        indices = np.sort(rng.integers(0, len(y), size=(draws, len(y))), axis=1)
        sampled_y, sampled_s = y[indices], s[indices]
        total_risk = sampled_y.sum(1)
        for col, fraction in enumerate((1, 5, 10, 20, 30)):
            k = (len(y)*fraction+99)//100
            tp = sampled_y[:, :k].sum(1)
            budget[fold-1, :, col, 0] = tp/k
            budget[fold-1, :, col, 1] = tp/total_risk
        for col, policy in enumerate(("half", "f2", "cost")):
            thresholds = [float(r["threshold"]) for r in selected if int(r["fold"]) == fold and r["policy"] == policy]
            assert len(thresholds) == 1
            flags = sampled_s >= thresholds[0]
            losses = np.where(sampled_y == 1, 3*~flags, flags)
            cost[fold-1, :, col] = losses.mean(1)
    lower, upper = np.quantile(budget.mean(axis=0), (.025, .975), axis=0)
    low_cost, high_cost = np.quantile(cost.mean(axis=0), (.025, .975), axis=0)
    return {"budget": {str(f): {"precision": [lower[i, 0], upper[i, 0]], "recall": [lower[i, 1], upper[i, 1]]}
                       for i, f in enumerate((1, 5, 10, 20, 30))},
            "cost": {p: [low_cost[i], high_cost[i]] for i, p in enumerate(("half", "f2", "cost"))}, "draws": draws}


def slice_table(observed, products):
    by_id = {sample.parent_asin: sample.history.ratings for sample in products}
    from types import SimpleNamespace
    for (model, fold), rows in observed.items():
        if model not in ("log_text", "log_base"):
            continue
        ids, truth, values = zip(*rows, strict=True)
        data = SimpleNamespace(ids=np.array(ids), y=np.array(truth), ratings=np.array([by_id[pid] for pid in ids]))
        yield from slices(data, np.arange(len(ids)), np.array(values), model, fold)


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=210, facecolor="white")
    plt.close(fig)


def plots(folder, code, variants, importance, coefficients, operation, oracle):
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    main = code / "runs/study_cv"
    fig, axis = plt.subplots(figsize=(6.0, 1.18), layout="constrained")
    axis.axis("off")
    axis.set(xlim=(0, 1), ylim=(0, 1))
    labels = ("Pinned\nreviews", "Clean and\norder", "First ten\nreviews", "Cross-fit\ntext", "Fit Logistic\nand rank", "Budget or\ncost rule")
    for i, label in enumerate(labels):
        x = .083+i*.166
        axis.text(x, .5, label, va="center", ha="center", bbox={"boxstyle": "round,pad=.36", "fc": "#eef3f8", "ec": "#315577"})
        if i < len(labels)-1:
            axis.annotate("", (x+.111,.5), (x+.051,.5), arrowprops={"arrowstyle": "->", "color": "#315577"})
    save(fig, folder, "pipeline")

    prepared = code / "data/prepared"
    samples = read_products(prepared / "products.csv.gz")
    outcomes = read_rows(code / "data/revision_workspace/outcomes.csv")
    risk = np.array([s.label == "RISK" for s in samples])
    span = np.array([(s.history.timestamps_ms[-1]-s.history.timestamps_ms[0])/86_400_000 for s in samples])
    delay = np.array([(int(r["t15_ms"])-int(r["t10_ms"]))/86_400_000 for r in outcomes])
    if [s.parent_asin for s in samples] != [r["parent_asin"] for r in outcomes]:
        raise ValueError("Outcome order disagrees with prepared products")
    fig, axes = plt.subplots(1, 3, figsize=(6.1, 2.0), layout="constrained")
    binning = np.linspace(0, np.log10(1+max(span)), 27)
    for i, color, label in ((False, "#315577", "NORMAL"), (True, "#a0472c", "RISK")):
        axes[0].hist(np.log10(1+span[risk==i]), bins=binning, density=True, histtype="step", color=color, label=label)
    axes[0].set(xlabel="log₁₀(1 + history days)", ylabel="Density")
    axes[0].legend(fontsize=7)
    axes[1].hist(np.log10(1+delay), bins=26, color="#315577")
    axes[1].set(xlabel="log₁₀(1 + outcome days)", ylabel="Products")
    star = np.array([np.mean(s.history.ratings) for s in samples])
    axes[2].boxplot([star[~risk], star[risk]], tick_labels=("NORMAL", "RISK"), widths=.45)
    axes[2].set(ylabel="Mean historical stars")
    save(fig, folder, "eda_extended")

    low_share = next(float(r["ap_risk"]) for r in read_rows(code/"runs/revision_cv/summary.csv")
                     if r["repeat"] == "1" and r["model"] == "low_ratio")
    ladder = (("Low-rating share", low_share), *[(label, mean(r["ap_risk"] for r in variants if r["repeat"]==1 and r["model"]==model))
             for label, model in (("Ordinal histogram", "ordinal_prior"),("Logistic base", "log_base"),
                                  ("Logistic context", "log_context"),("Logistic text", "log_text"))],
              ("Simulated latent risk", oracle["mean_ap"]))
    fig, ax = plt.subplots(figsize=(6.0, 2.17), layout="constrained")
    for i,(label,value) in enumerate(ladder):
        ax.hlines(i, risk.mean(), value, lw=2, color="#a8bbc9")
        ax.plot(value,i,"o", color="#a0472c" if i==5 else "#315577")
        ax.text(value+.006,i,f"{value:.3f}", va="center")
    ax.set(yticks=range(len(ladder)), yticklabels=[name for name,_ in ladder], xlim=(.18,.64), xlabel="Average precision")
    ax.invert_yaxis()
    save(fig, folder, "oracle")

    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.5), gridspec_kw={"width_ratios": (1.32,1)}, layout="constrained")
    top = coefficients[:7]
    heights = range(len(top))
    axes[0].barh(list(heights), [r["coefficient"] for r in top], color=["#315577" if r["coefficient"]>=0 else "#a0472c" for r in top])
    axes[0].set(yticks=list(heights), yticklabels=[r["feature"].replace("_", " ") for r in top], xlabel="Standardized log-odds coefficient")
    axes[0].invert_yaxis()
    for i, row in enumerate(importance):
        a, b, p = (row[k] for k in ("lower", "upper", "mean"))
        axes[1].errorbar(p, i, xerr=[[p-a],[b-p]], fmt="o", capsize=3, color="#315577")
    axes[1].set(yticks=range(len(importance)), yticklabels=[r["group"] for r in importance], xlabel="AP drop with block shuffled")
    save(fig, folder, "group_effects")

    budget = read_rows(main / "budget.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.0), layout="constrained")
    fractions = (1,5,10,20,30)
    for label, model, color in (("Logistic text", "log_text", "#315577"), ("CatBoost text", "cat_text", "#a0472c"), ("J48", "j48", ".4")):
        for ax,key in zip(axes,("precision","recall"),strict=True):
            delta = [mean(float(r[key]) for r in budget if r["model"]==model and int(r["budget"])==k)
                     -mean(float(r[key]) for r in budget if r["model"]=="log_base" and int(r["budget"])==k) for k in fractions]
            ax.plot(fractions, 100*np.array(delta), "o-", ms=3, label=label, color=color)
            ax.axhline(0, lw=.5, color=".5")
            ax.set(xlabel="Products reviewed (%)", ylabel=f"Δ {key} (pp)", xticks=fractions)
    axes[0].legend(fontsize=7)
    save(fig, folder, "budget_delta")

    cost = read_rows(main / "cost.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.2), layout="constrained")
    ratios = (1,2,3,5,10)
    for label, model, key in (("Logistic text", "log_text", "cost"), ("Logistic base", "log_base", "cost"),
                              ("Random at same budget", "log_text", "random_cost"), ("Alert all", "log_text", "all_cost")):
        gain = [mean(float(r["none_cost"])-float(r[key]) for r in cost if int(r["ratio"])==ratio and r["model"]==model) for ratio in ratios]
        axes[0].plot(ratios, gain, "o-", ms=3, label=label)
    axes[0].axhline(0, lw=.5, color=".5")
    axes[0].set(xlabel="Cost ratio (FN:FP)", ylabel="Savings vs no alerts", xticks=ratios)
    axes[0].legend(fontsize=6.5)
    for label, rows in operation.items():
        observed_rate, score = calibration_curve([r[0] for r in rows],[r[1] for r in rows], n_bins=8, strategy="quantile")
        axes[1].plot(score, observed_rate, "o-", ms=3, label=label.capitalize())
    axes[1].plot([0,1],[0,1],"--", color=".5", lw=.7)
    axes[1].legend(fontsize=7)
    axes[1].set(xlabel="Mean score", ylabel="Observed RISK", xlim=(0,.8), ylim=(0,.8))
    save(fig, folder, "cost_reliability")


def consolidate(code, parts, stage):
    archive = code / "runs/study_cv"
    original = metrics(archive / "metrics.csv")
    cohorts = [read_json(p / "manifest.json") for p in parts]
    if [p["repeat"] for p in cohorts] != [1,2,3] or not all(p["complete"] for p in cohorts):
        raise ValueError("Supply the three complete repeats in order")
    provenance = read_json(archive / "manifest.json")
    for key in ("products_sha256", "folds_sha256", "raw_sha256"):
        assert all(p[key] == provenance[key] for p in cohorts), key
    experimental = [r for part in parts for r in metrics(part / "metrics.csv")]
    lookup = {(r["repeat"],r["fold"]):r for r in original if r["model"]=="log_text"}
    for row in experimental:
        if row["model"] == "log_text":
            np.testing.assert_allclose(row["ap_risk"], lookup[row["repeat"],row["fold"]]["ap_risk"], atol=1e-10)
    complete_keys = {(i,j) for i in range(1,4) for j in range(1,11)}
    for model in set(r["model"] for r in experimental):
        found = [(r["repeat"],r["fold"]) for r in experimental if r["model"]==model]
        if len(found) != 30 or set(found) != complete_keys:
            raise ValueError(f"Incomplete experimental pairs for {model}")
    weka = read_rows(code / "runs/study_v3_weka/metrics.csv")
    weka_keys = {int(w["fold"]): float(w["ap"]) for w in weka if w["model"]=="selected"}
    weka_rows = [{**r, "model":"weka_selected", "ap_risk":weka_keys[r["fold"]]} for r in original
                 if r["repeat"]==1 and r["model"]=="j48"]
    trials = [(r["model"], "log_context" if r["model"]=="pruned_numeric" else "log_text") for r in experimental
              if r["repeat"]==1 and r["fold"]==1 and r["model"]!="log_text"]
    contrasts = family(original, MAIN, "matched")+family(original+weka_rows, WEKA, "weka")
    old = (("cat_text_tuned","cat_text"),("cat_text_catalog","cat_text"),("cat_text_rich_sequence","cat_text"),
           ("binomial_partial","binomial_base"),("binomial_text","log_text"))
    contrasts += family(original, old, "prior_sensitivities")
    contrasts += family(original+[r for r in experimental if r["model"]!="log_text"], trials, "v3_exploratory")
    csv_out(stage / "contrasts.csv", contrasts)
    csv_out(stage / "variant_metrics.csv", experimental)
    observed = observations(archive)
    flags = read_rows(parts[0] / "policies.csv")
    ops = bootstrap_ops(observed, flags)
    pooled = defaultdict(list)
    lookup = {(fold, pid): (y,p) for (model,fold),items in observed.items() if model=="log_text" for pid,y,p in items}
    calibration_scores = read_rows(parts[0] / "scores.csv")
    assert len(calibration_scores) == 2*len(lookup)
    for row in calibration_scores:
        y,p = lookup[int(row["fold"]),row["parent_asin"]]
        assert int(row["label"]) == y
        if row["model"] == "raw":
            np.testing.assert_allclose(float(row["score"]), p, atol=1e-9)
        pooled[row["model"]].append((y,float(row["score"])))
    ops["calibration"] = {name: {"brier": brier_score_loss(*zip(*v)), "log_loss": log_loss(*zip(*v))} for name,v in pooled.items()}
    write_json(stage / "operation.json", ops)
    csv_out(stage / "logistic_policies.csv", flags)
    samples = read_products(code / "data/prepared/products.csv.gz")
    csv_out(stage / "logistic_slices.csv", list(slice_table(observed, samples))+[r for r in read_rows(parts[0]/"slices.csv") if r["model"]!="log_text"])
    predictor = code / "models_text/LOGISTIC_TEXT.joblib"
    assert sha256_file(predictor) == read_json(code / "models_text/metadata.json")["checksums"][predictor.name]
    pipeline = joblib.load(predictor)
    weights = pipeline.named_steps["logisticregression"].coef_[0]
    coefficients = [{"feature": n, "coefficient": v, "odds_ratio": np.exp(v)}
                    for n,v in sorted(zip((*NAMES,*TEXT_NAMES),weights,strict=True), key=lambda pair: abs(pair[1]), reverse=True)]
    csv_out(stage / "coefficients.csv", coefficients)
    from scipy.stats import t
    importance = []
    perm = read_rows(parts[0] / "permutation.csv")
    for group in ("rating","text"):
        x=np.array([float(r["ap_drop"]) for r in perm if r["group"]==group])
        m, w=x.mean(), t.ppf(.975,len(x)-1)*x.std(ddof=1)*np.sqrt(1/len(x)+1/9)
        importance.append({"group":group,"mean":m,"lower":m-w,"upper":m+w})
    csv_out(stage / "group_permutation.csv", importance)
    with gzip.open(code / "data/study_workspace/reviews.jsonl.gz", "rt", encoding="utf-8") as stream:
        reviews = [r for line in stream for r in json.loads(line)[1]]
    write_json(stage / "data_profile.json", {"observed_reviews":len(reviews),"verified_share":mean(r[2] for r in reviews),
               "median_title_chars":float(np.median([len(r[0]) for r in reviews])),
               "median_body_chars":float(np.median([len(r[1]) for r in reviews]))})
    write_json(stage / "manifest.json", {"products_sha256":provenance["products_sha256"],"folds_sha256":provenance["folds_sha256"],
               "raw_sha256":provenance["raw_sha256"], "review_population":cohorts[0]["review_count"],
               "background_reviews":cohorts[0]["background_reviews"], "repeats":3,
               "review_preparation_seconds":cohorts[0]["seconds"], "repeat_seconds":[p["elapsed_seconds"] for p in cohorts],
               "platform":platform.platform(),"processor":platform.processor(), "baseline_verified":len(lookup)})
    plots(stage, code, original, importance, coefficients, pooled, read_json(archive / "oracle.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parts", type=Path, nargs=3, required=True)
    args = parser.parse_args()
    with staged_output(args.out.resolve()) as stage:
        consolidate(ROOT, args.parts, stage)
