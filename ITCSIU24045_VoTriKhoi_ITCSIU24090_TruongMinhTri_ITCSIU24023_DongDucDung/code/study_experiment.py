"""Paired classifiers, text ablations, and triage evaluation on the locked product folds."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from config import load_config
from data_io import sha256_file, staged_output, write_json
from evaluation import load_folds
from revision_experiment import (ROOT, cat, choose_threshold, csv_out, fit_and_score, measure,
                                 paired_intervals, read_rows)
from study_features import (GROUPS, NAMES, TEXT_NAMES, catalog_oof, crossfit_text, load_study, rich_patterns,
                            vocabulary_explanation)

REGULARIZATION = (.05, .5, 5.0)
COSTS = (1, 2, 3, 5, 10)
PRIMARY = ("log_base", "log_context", "log_text", "cat_base", "cat_context", "cat_text", "blend")
CONTRASTS = (("cat_base", "log_base"), ("cat_context", "log_context"), ("cat_text", "log_text"),
             ("blend", "cat_text"), ("cat_text", "cat_context"))
TUNE = (
    {"depth": 3, "learning_rate": .05, "l2_leaf_reg": 12, "iterations": 400},
    {"depth": 4, "learning_rate": .05, "l2_leaf_reg": 12, "iterations": 400},
    {"depth": 3, "learning_rate": .035, "l2_leaf_reg": 24, "iterations": 450},
    {"depth": 4, "learning_rate": .05, "l2_leaf_reg": 12, "iterations": 400,
     "monotone_constraints": {0: -1, 1: 1, len(NAMES): 1}},
)


def logistic(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, solver="liblinear", random_state=42))


def choose_c(splits):
    """Pick C using independently generated feature matrices for each inner split."""
    scores = {}
    for c in REGULARIZATION:
        scores[c] = np.mean([average_precision_score(y_val, logistic(c).fit(x_fit, y_fit).predict_proba(x_val)[:, 1])
                             for x_fit, y_fit, x_val, y_val in splits])
    return max(scores, key=scores.get)


def stratified(y, ids, seed, n=2):
    return list(StratifiedKFold(n, shuffle=True, random_state=seed).split(ids, y[ids]))


def matrices(data, train, test, seed):
    started = perf_counter()
    split_pairs = stratified(data.y, train, seed)
    a, b, options = crossfit_text(data, train, test, seed, split_pairs)
    result = {
        "base": (data.base[train], data.base[test]),
        "context": (data.context[train], data.context[test]),
        "text": (np.column_stack((data.context[train], a)), np.column_stack((data.context[test], b))),
    }
    return result, (perf_counter() - started) * 1000, split_pairs, options


def ranked_mean(a, b):
    return (rankdata(a) + rankdata(b)) / (2 * len(a))


def cost_threshold(y, p, ratio):
    unique = np.r_[np.nextafter(float(p.max()), np.inf), np.unique(p)[::-1]]
    order = np.argsort(p)
    pos = np.r_[0, np.cumsum(y[order])]
    idx = np.searchsorted(p[order], unique)
    alerts = len(y) - idx
    true_alerts = pos[-1] - pos[idx]
    cost = ratio * (y.sum() - true_alerts) + alerts - true_alerts
    return float(unique[np.argmin(cost)])


def alert_row(y, flags, ratio):
    tp = int(y[flags].sum())
    count = int(flags.sum())
    return {"alert_share": count / len(y), "precision": tp / count if count else 0.0,
            "recall": tp / int(y.sum()), "cost": (ratio * (int(y.sum()) - tp) + count - tp) / len(y)}


def budgets(y, p, ids, percent=(1, 5, 10, 20, 30)):
    order = np.lexsort((ids, -p))
    for target in percent:
        k = max(1, (len(y) * target + 99) // 100)
        flag = np.zeros(len(y), dtype=bool)
        flag[order[:k]] = True
        yield {"budget": target, **alert_row(y, flag, 3)}


def binomial_score(estimator, x, counts, exposure, test):
    numeric = np.asarray(x)
    weights = np.r_[counts, exposure - counts]
    truth = np.r_[np.ones(len(x)), np.zeros(len(x))]
    fit_mask = weights > 0
    parameter = "logisticregression__sample_weight" if isinstance(estimator, Pipeline) else "sample_weight"
    estimator.fit(np.concatenate((numeric, numeric))[fit_mask], truth[fit_mask], **{parameter: weights[fit_mask]})
    p = estimator.predict_proba(test)[:, 1]
    return 1 - (1 - p)**5 - 5 * p * (1 - p)**4


def ordinal_score(ratings, train, test):
    counts = np.eye(5)[ratings - 1].sum(1)
    # More weight on one-star histories while preserving all five ordinal categories.
    prior = counts[train].mean(0)
    weighted_loss = np.array([1.0, .7, .25, .04, 0.0])
    return ((counts[test] + prior) @ weighted_loss) / 20


def oracle(data):
    historical = (data.ratings <= 2).sum(1)
    total = historical + data.counts
    fit = minimize(lambda log_ab: -(betaln(np.exp(log_ab[0]) + total, np.exp(log_ab[1]) + 15 - total)
                    - betaln(*np.exp(log_ab))).sum(), np.log([1.0, 5.0]), method="L-BFGS-B",
                   bounds=[(-8, 10), (-8, 10)])
    if not fit.success:
        raise RuntimeError(f"Joint beta-binomial fit failed: {fit.message}")
    a, b = np.exp(fit.x)
    rng = np.random.default_rng(42)
    ap = []
    for _ in range(120):
        p = rng.beta(a, b, len(data.y))
        q = 1 - (1 - p)**5 - 5 * p * (1 - p)**4
        y = rng.binomial(5, p) >= 2
        ap.append(average_precision_score(y, q))
    return {"alpha": float(a), "beta": float(b), "mean_ap": float(np.mean(ap)),
            "simulation_interval": np.quantile(ap, [.025, .975]).tolist(), "iterations": len(ap)}


def archived_j48(reference):
    groups = defaultdict(list)
    for row in read_rows(reference / "predictions.csv"):
        if row["model"] == "j48":
            groups[int(row["fold_id"])].append(row)
    return {fold: {row["parent_asin"]: (int(row["y_true"]), float(row["p_risk"])) for row in values}
            for fold, values in groups.items()}


def inner_study(data, train, seed, config, tune):
    names = ("base", "context", "text")
    scores = {name: [] for name in names}
    fit_rows, search = [], defaultdict(list)
    for a, b in stratified(data.y, train, seed):
        fit, val = train[a], train[b]
        features, _, _, _ = matrices(data, fit, val, seed)
        for name in names:
            x, z = features[name]
            scores[name].append((x, data.y[fit], z, data.y[val]))
        fit_rows.append((b, features, data.y[fit], data.y[val]))
        if tune:
            x, z = features["text"]
            for idx, options in enumerate(TUNE):
                estimator = cat(config, seed, **options)
                estimator.fit(x, data.y[fit], eval_set=(z, data.y[val]), early_stopping_rounds=25, use_best_model=True)
                search[idx].append((average_precision_score(data.y[val], estimator.predict_proba(z)[:, 1]),
                                    estimator.tree_count_))
    selected = {name: choose_c(items) for name, items in scores.items()}
    train_scores = {name: np.empty(len(train)) for name in ("log_base", "log_text", "cat_base", "cat_context", "cat_text")}
    if tune:
        for b, features, y_fit, _ in fit_rows:
            for name in train_scores:
                family, representation = name.split("_")
                estimator = logistic(selected[representation]) if family == "log" else cat(config, seed)
                train_scores[name][b] = fit_and_score(estimator, features[representation], y_fit)[0]
    return selected, train_scores, search


def slices(data, test, probabilities, name, fold):
    low = (data.ratings[test] <= 2).sum(1)
    rows = []
    for label, mask in (*[(str(i), low == i) for i in range(4)], ("4+", low >= 4), ("0–2", low <= 2)):
        yy, pp = data.y[test][mask], probabilities[mask]
        score = average_precision_score(yy, pp)
        top = next(budgets(yy, pp, data.ids[test][mask], (5,)))
        rows.append({"fold": fold, "model": name, "group": label, "n": len(yy), "risk": int(yy.sum()),
                     "ap": score, "lift": score / yy.mean(), "recall_half": float((pp[yy == 1] >= .5).mean()),
                     "precision_top5": top["precision"], "recall_top5": top["recall"]})
    return rows


def extras(data, train, test, maps, options, config, seed, model_score, fold):
    context, text = maps["context"], maps["text"]
    rows = {}
    for name, selection in (("text_all", [0]), ("text_four_channels", range(4)),
                            ("text_word_char", range(5)), ("text_review_level", range(5, 10)),
                            ("text_only", range(10))):
        indices = len(NAMES) + np.array(list(selection))
        rows[name] = fit_and_score(logistic(options["text"]), (text[0][:, indices], text[1][:, indices]), data.y[train])
    rows["ordinal_prior"] = (ordinal_score(data.ratings, train, test), 0.0, 0.0)
    rows["binomial_text"] = (binomial_score(cat(config, seed), text[0], data.counts[train],
                                            np.full(len(train), 5), text[1]), 0.0, 0.0)
    for name, add_partial in (("binomial_base", False), ("binomial_partial", True)):
        x, z = maps["base"]
        amounts, exposure = data.counts[train], np.full(len(train), 5)
        if add_partial:
            x = np.vstack((x, data.partial))
            amounts = np.r_[amounts, data.partial_counts]
            exposure = np.r_[exposure, data.partial_exposure]
        rows[name] = (binomial_score(logistic(.5), x, amounts, exposure, z), 0.0, 0.0)
    low_train = (data.ratings[train] <= 2).sum(1) <= 2
    low_test = (data.ratings[test] <= 2).sum(1) <= 2
    specialised = model_score.copy()
    specialised[low_test] = fit_and_score(logistic(options["text"]),
                                          (text[0][low_train], text[1][low_test]), data.y[train][low_train])[0]
    rows["low_specialist"] = (specialised, 0.0, 0.0)
    return rows


def summarize(metrics):
    grouped = defaultdict(list)
    for row in metrics:
        grouped[(row["repeat"], row["model"])].append(row)
    return [{"repeat": repeat, "model": name, **{
        key: float(np.mean([row[key] for row in group]))
        for key in ("ap_risk", "roc_auc", "accuracy", "f1_risk", "precision_risk", "recall_risk", "fit_ms", "score_ms",
                    "shared_text_ms", "shared_nested_ms")}, "ap_sd": float(np.std([row["ap_risk"] for row in group], ddof=1))
        if len(group) > 1 else 0.0}
            for (repeat, name), group in grouped.items()]


def compare(metrics):
    return paired_intervals(metrics, CONTRASTS) + paired_intervals(
        [r for r in metrics if r["repeat"] == 1],
        (("cat_text_tuned", "cat_text"), ("cat_text_catalog", "cat_text"), ("cat_text_rich_sequence", "cat_text"),
         ("binomial_partial", "binomial_base")))


def run(data, reference, config, output, repeats, only_fold, part=None):
    folds = load_folds(reference / "folds.csv", data.samples)
    assignment = np.array([folds[pid] for pid in data.ids])
    repeated = [[(np.flatnonzero(assignment != f), np.flatnonzero(assignment == f)) for f in range(1, 11)]]
    for seed in range(43, 42 + repeats):
        repeated.append(stratified(data.y, np.arange(len(data.ids)), seed, n=10))
    j48 = archived_j48(reference)
    metrics, probabilities, decisions, threshold_costs, top, breakdown, parameters, patterns, ablations, explain = (
        [] for _ in range(10)
    )
    with staged_output(output) as stage, threadpool_limits(limits=2):
        for repeat, outer in enumerate(repeated, 1):
            if part is not None and repeat != part[0]:
                continue
            seed = 41 + repeat
            for fold, (train, test) in enumerate(outer, 1):
                if (only_fold and fold != only_fold) or (part is not None and not part[1] <= fold <= part[2]):
                    continue
                start = perf_counter()
                maps, text_ms, pairs, text_options = matrices(data, train, test, seed)
                tuning_start = perf_counter()
                chosen, train_scores, search = inner_study(data, train, seed, config, repeat == 1)
                selection_ms = (perf_counter() - tuning_start) * 1000
                y, ids = data.y[test], data.ids[test]

                def record(model, p, fit=0, score=0):
                    measurement = {"repeat": repeat, "fold": fold, "model": model, "n_train": len(train), "n_test": len(test),
                                   **measure(y, p, ids), "fit_ms": fit, "score_ms": score,
                                   "shared_text_ms": text_ms if ("text" in model or model == "blend") else 0,
                                   "shared_nested_ms": selection_ms}
                    metrics.append(measurement)
                    if repeat == 1:
                        probabilities.extend({"model": model, "fold": fold, "parent_asin": pid, "label": int(truth), "score": float(pp)}
                                             for pid, truth, pp in zip(ids, y, p, strict=True))
                        top.extend({"model": model, "fold": fold, **row} for row in budgets(y, p, ids))

                scored = {}
                for model in PRIMARY[:-1]:
                    family, representation = model.split("_")
                    estimator = logistic(chosen[representation]) if family == "log" else cat(config, seed)
                    prediction = fit_and_score(estimator, maps[representation], data.y[train])
                    scored[model] = prediction[0]
                    record(model, *prediction)
                    if model == "cat_text" and repeat == 1:
                        for column in ("low_ratio", "all"):
                            idx = (*NAMES, *TEXT_NAMES).index(column)
                            valid = maps["text"][1].copy()
                            valid[:, idx] = np.random.default_rng(42 + fold).permutation(valid[:, idx])
                            explain.append({"fold": fold, "feature": column, "statistic": "permutation_delta_ap",
                                            "at": "", "value": float(average_precision_score(y, scored[model]) -
                                                                      average_precision_score(y, estimator.predict_proba(valid)[:, 1]))})
                            for value in np.quantile(maps["text"][0][:, idx], [.1, .3, .5, .7, .9]):
                                valid[:, idx] = value
                                explain.append({"fold": fold, "feature": column, "statistic": "partial_dependence",
                                                "at": float(value), "value": float(estimator.predict_proba(valid)[:, 1].mean())})
                record("blend", ranked_mean(scored["log_text"], scored["cat_text"]))
                parameters.append({"repeat": repeat, "fold": fold, "log_base_c": chosen["base"],
                                   "log_context_c": chosen["context"], "log_text_c": chosen["text"],
                                   "text_c": text_options[0], "text_min_df": text_options[1],
                                   "candidate": "", "inner_ap": "", "trees": "", "selected": ""})
                if repeat == 1:
                    jp = np.array([j48[fold][pid][1] for pid in ids])
                    if not all(j48[fold][pid][0] == label for pid, label in zip(ids, y, strict=True)):
                        raise ValueError("Archived J48 truth differs from the locked fold")
                    record("j48", jp)
                    best = max(search, key=lambda idx: np.mean([p for p, _ in search[idx]]))
                    for idx, found in search.items():
                        parameters.append({"repeat": repeat, "fold": fold, "log_base_c": "", "log_context_c": "",
                                           "log_text_c": "", "text_c": "", "text_min_df": "", "candidate": idx,
                                           "inner_ap": float(np.mean([p for p, _ in found])),
                                           "trees": int(np.median([n for _, n in found])), "selected": idx == best})
                    tuning = dict(TUNE[best], iterations=int(np.median([n for _, n in search[best]])))
                    record("cat_text_tuned", *fit_and_score(cat(config, seed, **tuning), maps["text"], data.y[train]))
                    for name, values in extras(data, train, test, maps, chosen, config, seed, scored["cat_text"], fold).items():
                        record(name, *values)
                        if name == "low_specialist":
                            breakdown.extend(slices(data, test, values[0], name, fold))
                    for group, columns in (*GROUPS.items(), ("neutral_and_span", ("neutral_ratio", "span_days", "log_span"))):
                        selected = [NAMES.index(name) for name in columns]
                        variants = {"leave_out": np.delete(np.arange(len(NAMES)), selected)}
                        if group != "neutral_and_span":
                            variants["add_in"] = [*range(6), *selected]
                        for mode, idx in variants.items():
                            p, _, _ = fit_and_score(logistic(chosen["context"]),
                                                    (data.context[train][:, idx], data.context[test][:, idx]), data.y[train])
                            ablations.append({"fold": fold, "group": group, "mode": mode,
                                              "ap": average_precision_score(y, p)})
                    breakdown.extend(slices(data, test, scored["cat_text"], "cat_text", fold))
                    if data.manifest["catalog_matches"]:
                        left, right = catalog_oof(data, train, test, pairs)
                        record("cat_text_catalog", *fit_and_score(cat(config, seed),
                               (np.column_stack((maps["text"][0], left)), np.column_stack((maps["text"][1], right))), data.y[train]))
                    left, right, vocab = rich_patterns(data, train, test)
                    patterns.extend({"fold": fold, **row} for row in vocab)
                    record("cat_text_rich_sequence", *fit_and_score(cat(config, seed),
                           (np.column_stack((maps["text"][0], left)), np.column_stack((maps["text"][1], right))), data.y[train]))
                    for name, probs in train_scores.items():
                        for ratio in COSTS:
                            pp = scored[name]
                            threshold = cost_threshold(data.y[train], probs, ratio)
                            entry = alert_row(y, pp >= threshold, ratio)
                            threshold_costs.append({"fold": fold, "model": name, "ratio": ratio,
                                                    "threshold": threshold, **entry,
                                                    "none_cost": ratio * float(y.mean()), "all_cost": float(1 - y.mean()),
                                                    "random_cost": ratio * float(y.mean()) * (1-entry["alert_share"])
                                                                   + float(1-y.mean())*entry["alert_share"]})
                    for name, threshold in (("half", .5), ("f2", choose_threshold(data.y[train], train_scores["cat_text"])),
                                            ("cost", cost_threshold(data.y[train], train_scores["cat_text"], 3))):
                        decisions.append({"fold": fold, "policy": name, "threshold": threshold,
                                          **alert_row(y, scored["cat_text"] >= threshold, 3)})
                    if fold == 1:
                        csv_out(stage / "top_terms.csv", vocabulary_explanation(data, train))
                print(f"Study repeat {repeat} fold {fold:02} ({perf_counter()-start:.1f}s)", flush=True)
        for name, rows in (("metrics", metrics), ("summary", summarize(metrics)), ("predictions", probabilities), ("thresholds", decisions),
                           ("budget", top), ("cost", threshold_costs), ("slices", breakdown), ("settings", parameters),
                           ("patterns", patterns), ("contrasts", compare(metrics)), ("feature_ablation", ablations),
                           ("explanations", explain)):
            if rows:
                csv_out(stage / f"{name}.csv", rows)
        write_json(stage / "oracle.json", oracle(data))
        write_json(stage / "manifest.json", {**data.manifest, "repeats": repeats, "complete": only_fold is None and part is None,
                                              "part": part,
                                              "folds_sha256": sha256_file(reference / "folds.csv")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    cli.add_argument("--revision", type=Path, default=ROOT / "data/revision_workspace")
    cli.add_argument("--workspace", type=Path, default=ROOT / "data/study_workspace")
    cli.add_argument("--reference", type=Path, default=ROOT / "runs/experiment_01")
    cli.add_argument("--config", type=Path, default=ROOT / "config.appliances.json")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    cli.add_argument("--fold", type=int, choices=range(1, 11))
    cli.add_argument("--part", type=int, nargs=3, metavar=("REPEAT", "FIRST_FOLD", "LAST_FOLD"))
    args = cli.parse_args()
    if args.part and (args.fold or not 1 <= args.part[0] <= args.repeats or not 1 <= args.part[1] <= args.part[2] <= 10):
        cli.error("Use a valid repeat and fold range with --part")
    run(load_study(args.prepared, args.revision, args.workspace), args.reference, load_config(args.config),
        args.out.resolve(), args.repeats, args.fold, args.part)
