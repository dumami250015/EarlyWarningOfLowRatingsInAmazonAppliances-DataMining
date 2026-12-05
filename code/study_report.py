"""Build the final paper from the matched-model, transfer, and Weka study artifacts."""
import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from reportlab.platypus import KeepTogether, Paragraph, Table
from scipy.stats import t as student_t

from build_report import MEMBERS, WIDTH, fmt, percent, small_caps
from data_io import read_json, read_products
from revision_report import Paper, REFERENCES, REPOSITORY_URL
from study_figures import DISPLAY, FOCAL
from revision_experiment import ROOT, read_rows

STUDY_REFERENCES = (
    ("Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6, 65–70.",
     "https://www.jstor.org/stable/4615733"),
    ("le Cessie, S., & van Houwelingen, J. C. (1992). Ridge estimators in logistic regression. Applied Statistics, 41, 191–201.",
     "https://doi.org/10.2307/2347628"),
    ("Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. JMLR, 12, 2825–2830.",
     "https://www.jmlr.org/papers/v12/pedregosa11a.html"),
    ("Weinberger, K., Dasgupta, A., Langford, J., Smola, A., & Attenberg, J. (2009). Feature hashing for large scale multitask learning. ICML.",
     "https://doi.org/10.1145/1553374.1553516"),
    ("McAuley Lab. Amazon Reviews’23. Data fields, downloads and dataset documentation.",
     "https://amazon-reviews-2023.github.io/"),
)


def keep(paper, action):
    offset = len(paper.story)
    action()
    paper.story[offset:] = [KeepTogether(paper.story[offset:])]


def average(rows, key):
    return mean(float(row[key]) for row in rows)


def by(rows, **values):
    return [row for row in rows if all(str(value) == row[key] for key, value in values.items())]


def effects(rows, candidate, reference):
    return by(rows, candidate=candidate, reference=reference)[0]


def signed(value, digits=4):
    return f"{float(value):+.{digits}f}"


def confidence(row):
    return f"[{signed(row['ci_low'])}, {signed(row['ci_high'])}]"


def format_arff(path):
    header, data = path.read_text(encoding="utf-8").split("@DATA", 1)
    rows = [line for line in data.strip().splitlines() if line.strip()]
    normal = [row for row in rows if row.endswith(",NORMAL")][:2]
    risk = next(row for row in rows if row.endswith(",RISK"))
    values = []
    for row in [*normal, risk]:
        fields = row.split(",")
        values.append(",".join([*(f"{float(value):.4f}" for value in fields[:-1]), fields[-1]]))
    return header.strip() + "\n@DATA\n" + "\n".join(values)


def report(code, output):
    runs = code / "runs"
    cv, wk, transfer, images = (runs / name for name in ("study_cv", "study_weka", "study_transfer", "study_figures"))
    saved = code / "models_text"
    meta, inference = read_json(saved / "metadata.json"), read_json(saved / "latency.json")
    data = code / "data/prepared"
    profile = read_json(data / "data_profile.json")
    fit = read_json(cv / "manifest.json")
    week = read_json(wk / "manifest.json")
    if not (fit["complete"] and fit["repeats"] == 3 and week["complete"]
            and fit["folds_sha256"] == week["folds_sha256"]
            and fit["products_sha256"] == profile["products_sha256"] == meta["products_sha256"]):
        raise ValueError("Complete, matched study artifacts and the saved bundle are required")
    title = "Early Warning of Low Ratings in Amazon Appliances"
    size, risk = profile["products_used"], profile["risk_count"]
    prevalence = risk / size
    cv_summary = read_rows(cv / "summary.csv")
    primary = {row["model"]: row for row in by(cv_summary, repeat=1)}
    weka = read_rows(wk / "metrics.csv")
    nested = read_rows(wk / "selection.csv")
    contrasts = read_rows(cv / "contrasts.csv")
    reference = runs / "experiment_01"
    previous_patterns = read_rows(runs / "revision_legacy/paired_intervals.csv")
    current_patterns = read_rows(cv / "patterns.csv")
    budgets = read_rows(cv / "budget.csv")
    policies = read_rows(cv / "thresholds.csv")
    cost = read_rows(cv / "cost.csv")
    dates = read_rows(transfer / "calendar.csv")
    date_intervals = read_rows(transfer / "calendar_intervals.csv")
    grouped = read_rows(transfer / "title_clusters.csv")
    model = meta["recommended"]
    ranking = DISPLAY[model]
    best_5 = by(budgets, model=model, budget=5)
    f2 = by(policies, policy="f2")
    text_gap = effects(contrasts, "cat_text", "cat_context")
    methods_gap = effects(contrasts, "cat_text", "log_text")
    seq_gap = effects(contrasts, "cat_text_rich_sequence", "cat_text")
    reference_j48 = by(read_rows(runs / "revision_weka/summary.csv"), model="j48")[0]
    lat = inference[model]
    delta_calendar = [float(a["ap_risk"]) - float(b["ap_risk"])
                      for a, b in zip(by(dates, model="cat_text"), by(dates, model="cat_base"), strict=True)]
    repository = REPOSITORY_URL.removesuffix(".git")
    p = Paper()
    p.add(small_caps(title, 18), "cover")
    authors = [Paragraph(f"<b>{escape(name)}</b><br/>{student_id}", p.styles["author"]) for name, student_id in MEMBERS]
    p.story.append(Table([authors], colWidths=[WIDTH/3]*3, hAlign="LEFT", style=[("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    p.add("ABSTRACT", "abstract_head")
    p.add(
        f"We predict whether at least two of the next five reviews will rate an Amazon Appliances product one or two stars. "
        f"The first ten reviews supply all deployed inputs. Among {size:,} eligible products, {risk:,} were positive "
        f"({percent(prevalence)}). On matched text inputs across 30 paired splits, mean average precision (AP) was "
        f"{fmt(average(by(cv_summary, model='cat_text'), 'ap_risk'),4)} for CatBoost and "
        f"{fmt(average(by(cv_summary, model='log_text'), 'ap_risk'),4)} for Logistic. The paired difference was "
        f"{signed(methods_gap['delta_ap'])} (corrected 95% CI {confidence(methods_gap)}). Adding text to CatBoost "
        f"context changed AP by {signed(text_gap['delta_ap'])}. The richer sequence analysis changed AP by "
        f"{signed(seq_gap['delta_ap'])} in the ten-fold ablation. Across calendar cutoffs, the text-branch AP change over base "
        f"ranged from {signed(min(delta_calendar))} to {signed(max(delta_calendar))}. At a 5% review budget, "
        f"{ranking} achieved {percent(average(best_5, 'precision'), 1)} precision and "
        f"{percent(average(best_5, 'recall'), 1)} recall. CatBoost's F2 policy flagged "
        f"{percent(average(f2, 'alert_share'), 1)} of products for {percent(average(f2, 'recall'), 1)} recall. "
        f'The code is available at: <link href="{repository}" color="#173e76"><font size="7.6">'
        f'{repository}</font></link>.', "abstract")

    p.section("1. Introduction")
    p.add("Early warning can direct limited review capacity to products whose subsequent ratings suggest recurring problems. "
          "Data mining extracts patterns from observed data. Supervised machine learning estimates outcomes for new observations "
          "from examples whose outcomes are known. This study uses both to evaluate low-rating risk in Amazon Reviews’23 "
          "(Hou et al., 2024).")
    p.add("<b>RQ1.</b> Do nonlinear classifiers add value when compared with a linear model on the same predictors? "
          "<b>RQ2.</b> Which history, context, text and sequence features contribute to ranking and how well do they transfer? "
          "<b>RQ3.</b> How many risks can a reviewer find under fixed capacity or different error costs?")

    p.section("2. Data Pre-Processing")
    p.sub("2.1 Raw Data Overview")
    date_range = profile["clean_timestamp_range_utc"]
    p.add(f"The pinned Appliances file contains {profile['raw_rows']:,} reviews and ten fields. Clean review times range from "
          f"{date_range[0][:10]} to {date_range[1][:10]} UTC. The catalog is a separate crawl snapshot (McAuley Lab, n.d.). "
          "Store and category enter only a sensitivity analysis that assumes the fields were available historically. "
          "Catalog prices and lifetime aggregates are excluded.")
    p.table(("Raw fields", "Use"), [
        ("rating, timestamp", "Order reviews, form observed features and determine the future outcome."),
        ("parent_asin, asin, user_id", "Group and deduplicate records. Use variant and reviewer counts as predictors."),
        ("title, text", "First-ten text and text-length features."),
        ("verified_purchase", "First-ten status and availability features."),
        ("helpful_vote", "Excluded because vote counts lack an as-of timestamp."),
        ("images", "Excluded from the analysis of numeric, text and sequence features."),
    ], (142, 278), "The ten raw fields and their roles. Raw identifiers are omitted from all classifier inputs.")
    p.figure(images / "data.png", "Clean star counts (left) and cohort risk by decision year (right).")
    p.add("Figure 1 shows that five-star reviews predominate. The minority of one- and two-star reviews supports the choice "
          "of a distinct low-rating outcome. Observed risk varies non-monotonically by calendar year, motivating forward tests.")
    p.sub("2.2 Data Cleaning Process")
    p.add("Validate nonblank parent, variant and reviewer IDs, integral ratings in [1,5], and in-range UTC milliseconds. "
          "The event key is parent, timestamp, variant, reviewer and rating. Preserve valid extreme ratings and long gaps. "
          "Parent products contribute one sample. Ties within the first 15 events or between events 15 and 16 make the "
          "decision history or outcome window ambiguous and are excluded.")
    p.add(f"Removing {profile['duplicates_removed']:,} duplicated events left {profile['clean_reviews']:,} reviews for "
          f"{profile['products_total']:,} parents. Excluding {profile['products_under_15']:,} parents with fewer than 15 valid "
          f"reviews and {profile['products_tied_timestamp']:,} with ambiguous chronology yielded {size:,} labeled products "
          f"({profile['normal_count']:,} NORMAL and {risk:,} RISK).")
    p.sub("2.3 Data Transformation")
    p.add("The target is two or more low ratings (1–2 stars) among reviews 11–15. The labeled CSV stores parent_asin (string), "
          "history_ratings and history_timestamps_ms (arrays of ten integers), future_low_count (integer) and label (enum). "
          "The keyed history workspace "
          "adds context aggregates and ten ordered title/body/verified/variant-change records. A separate outcomes table "
          "contains decision and label timestamps. Text and optional catalog fields are processed at split time. "
          "Table 2 shows the predictors and Table 3 displays examples from both classes.")
    p.table(("Group", "Predictors and definition", "Columns"), [
        ("Base", "Mean rating, low/neutral/high shares, last rating and elapsed days.", 6),
        ("Dispersion", "Rating SD and one-star count.", 2),
        ("Recency & order", "Means and low counts in last 3/5, slope, longest low run, reviews since low.", 7),
        ("Gaps", "log1p span, median/last/min gap, and gap coefficient of variation.", 5),
        ("Variant & reviewer", "Variant count, most common variant's share, reviewer count.", 3),
        ("Verified and length", "Verified/known shares and mean log lengths of review, low-review and title text.", 5),
        ("Text", "Scores from 5 document views and 5 pooled individual-review scores.", 10),
        ("Exploratory", "Up to 12 rich sequence counts, and 2 separately tested catalog encodings.", "≤14"),
    ], (115, 247, 58), "Feature families. Context comprises the first six rows, giving 28 numeric columns.")
    samples = read_products(data / "products.csv.gz")
    examples = [*([x for x in samples if x.label == "NORMAL"][:3]), *([x for x in samples if x.label == "RISK"][:2])]
    p.table(("Parent ID", "First ten ratings", "Future low", "Label"),
            [(s.parent_asin, " ".join(map(str, s.history.ratings)), s.future_low_count, s.label) for s in examples],
            (104, 154, 79, 83), "Clean product example rows. The corresponding timestamp arrays are archived with the products.")
    p.figure(images / "slices_and_correlation.png", "Observed RISK by historical low count, with 95% Wilson intervals (left), "
             "and Pearson correlation of the base predictors (right).")
    p.add("Observed risk rises from roughly 7% among products with no low historical ratings to about 63% among those with "
          "at least four. The three rating shares sum to one. The six-feature descriptive Logistic baseline uses a redundant "
          "parameterization with ridge shrinkage. We also test dropping neutral share and span measures as a stability sensitivity. "
          "The earlier span distributions overlap considerably. Feature-group ablations test whether this holds for prediction.")

    p.section("3. Classification/Prediction Algorithm")
    p.sub("3.1 Model Selection")
    selections = Counter(row["best"] for row in nested)
    selection_text = ", ".join(f"{escape(name)} ({n}/10)" for name, n in selections.most_common())
    tree_candidate = week["step2_artifact"]["candidate"]
    tree_options = " ".join(week["options"][tree_candidate][1])
    p.add("The official Step 2 deliverable is a Weka J48 pruned C4.5 tree, <b>DECISIONTREE.model</b>, which supplies an "
          f"interpretable reference (Quinlan, 1993; Hall et al., 2009). The full-cohort export uses <b>{tree_options}</b>. "
          "The separate nested Weka selector tests "
          "pruned J48, depth-limited RandomForest, ridge Logistic, SimpleLogistic, Bagging/REPTree and boosted stumps. "
          f"It uses two inner folds to select within each outer train partition. Inner winners were {selection_text}. "
          "The selector and the J48 deliverable answer different evaluation questions (le Cessie &amp; van Houwelingen, 1992).")
    p.sub("3.2 Implementation Process")
    p.add(f"Python uses JPype and python-weka-wrapper3 to call Weka {week['environment']['weka']} on Java "
          f"{week['environment']['java']} on Windows. Each cleaned product becomes an ARFF row with six numeric "
          "features followed by a nominal NORMAL/RISK class. Integration challenges were matching attribute order and class-last "
          "headers, preserving NORMAL/RISK ordering for probability extraction, masking held-out classes, and separating "
          "JVM output from machine-readable prediction output. Nested model selection and text stacking require additional "
          "passes to keep the validation labels outside training features. The ARFF example displays real rows rounded "
          "for readability (University of Waikato, 2026).")
    keep(p, lambda: p.code(format_arff(reference / "fold_01/train_base.arff")))
    p.sub("3.3 Results")
    p.add(f"The default J48's mean grouped-score AP was {fmt(average(nested, 'j48_grouped_ap'), 4)} with "
          f"{fmt(average(nested, 'j48_unique_scores'), 1)} distinct test scores per fold. The pessimistic and optimistic "
          f"within-tie orderings give mean AP {fmt(average(nested, 'j48_tie_pessimistic_ap'), 4)} and "
          f"{fmt(average(nested, 'j48_tie_optimistic_ap'), 4)}. These label-dependent bounds diagnose score granularity "
          "and do not constitute achievable estimators. Table 4 gives fold-wise model performance and timings.")
    p.add(f"Restricting RandomForest to depth six gave {fmt(average(by(weka, model='rf_depth6'), 'ap'), 4)} AP. "
          f"The earlier screening configuration reached "
          f"{fmt(by(read_rows(runs / 'revision_weka/summary.csv'), model='random_forest')[0]['ap_risk'], 4)} "
          "on the same products. The forest comparison is sensitive to configuration.")
    p.add(f"At threshold 0.5 the default tree achieved {percent(reference_j48['accuracy'],1)} accuracy, "
          f"{percent(reference_j48['precision_risk'],1)} RISK precision and {percent(reference_j48['recall_risk'],1)} RISK recall. "
          f"The selected Step 2 tree averaged {percent(average(by(weka, model='step2_j48'), 'accuracy'),1)} accuracy "
          "when its configuration was chosen inside each training fold.")

    p.section("4. Improvement of Results")
    p.sub("4.1 Methodology")
    p.add("Compare regularized Logistic on standardized predictors with CatBoost on the same base, context and context-plus-text "
          "inputs (Pedregosa et al., 2011; Prokhorenkova et al., 2018). Select Logistic C from 0.05, 0.5, and 5 using "
          "inner AP. Average normalized ranks of the two independently fitted models for a score-level blend. The fixed "
          "CatBoost branch uses 300 trees, depth four and learning rate 0.05. A nested sensitivity compares four "
          "regularized configurations including monotonic constraints and selects an early-stopped tree count.")
    p.add("Text uses lowercase accent-stripped, English stopword-filtered word unigrams and bigrams with 32,768 hash buckets "
          "(Weinberger et al., 2009). Views use all reviews, reviews with 1–2 stars, last three reviews and titles. A fifth "
          "scores last-three text using character 3–4 grams. Choose C/minimum document frequency among (0.5,3), (2,3), "
          "and (2,10) inside the fit partition. Each product receives text scores from fits excluding its own labels. "
          "The sixth learner uses L2-regularized SGD logistic loss at the individual-review level, then aggregates maximum, "
          "mean, top-two mean, last-three mean, and maximum over low-rated reviews. The text learners use unweighted labels. "
          "All ten reviews of a product stay "
          "together in cross-fitting. TF-IDF and the included hash buckets use training frequencies only.")
    p.add("For exploratory analysis, PrefixSpan mines ordered low/mid/high subsequences (Pei et al., 2004). The richer "
          "variant mines contiguous last-five windows over ratings, gap, verified flag and whether the variant is "
          "unchanged. It filters and ranks candidates by training support and risk enrichment. Sequence counts are "
          "evaluated after text as a separate block. The deployable text models use neither sequences nor catalog snapshots.")
    p.sub("4.2 Comparison of Results")
    primary_rows = [("Weka J48 (default)", primary["j48"]["ap_risk"], primary["j48"]["ap_sd"], reference_j48["roc_auc"],
                     reference_j48["accuracy"], reference_j48["f1_risk"], reference_j48["fit_ms"], reference_j48["predict_ms"])]
    for name, label in (("step2_j48", "Weka J48 (Step 2)"), ("selected", "Weka nested selector"),
                        ("simple_logistic", "Weka SimpleLogistic")):
        rows = by(weka, model=name)
        primary_rows.append((label, average(rows, "ap"), np.std([float(r["ap"]) for r in rows]),
                             *(average(rows, k) for k in ("roc_auc", "accuracy", "f1_risk", "fit_ms", "score_ms"))))
    for name in ("log_base", "cat_base", "log_context", "cat_context", "log_text", "cat_text", "blend", "cat_text_tuned"):
        r = primary[name]
        primary_rows.append((DISPLAY.get(name, {"log_context": "Logistic context", "cat_text_tuned": "CatBoost text, tuned"}.get(name, name)),
                             *(r[k] for k in ("ap_risk", "ap_sd", "roc_auc", "accuracy", "f1_risk", "fit_ms", "score_ms"))))
    p.table(("Model", "AP ± SD", "ROC AUC", "Accuracy", "F1 RISK", "Fit ms", "Score ms"),
            [(n, f"{fmt(a,4)} ± {fmt(sd,4)}", fmt(roc), "—" if n == "Rank blend" else fmt(acc),
              "—" if n == "Rank blend" else fmt(f),
              "—" if n == "Rank blend" else fmt(fit_ms, 0),
              "—" if n == "Rank blend" else fmt(score_ms, 0)) for n, a, sd, roc, acc, f, fit_ms, score_ms in primary_rows],
            (111, 84, 48, 49, 44, 38, 46), "Primary comparison on ten common test folds. Accuracy and RISK F1 use threshold 0.5. "
            "Blend has no additional fit or probability scale.")
    p.figure(images / "ap_intervals.png", "Thirty-fold means and approximate corrected intervals. Use paired contrasts to compare systems.")
    labels = {"log_base": "Logistic base", "log_context": "Logistic context", "log_text": "Logistic text",
              "cat_text_catalog": "Text + catalog", "cat_text_rich_sequence": "Text + sequences", "blend": "Rank blend",
              "cat_text_tuned": "Tuned text", "binomial_partial": "Partial-label count", "binomial_base": "Complete count"}
    p.table(("Paired contrast", "Pairs", "Delta AP", "Corrected 95% CI", "Holm p"),
            [(f"{labels.get(row['candidate'], DISPLAY.get(row['candidate'], row['candidate']))} vs "
              f"{labels.get(row['reference'], DISPLAY.get(row['reference'], row['reference']))}",
              row["pairs"], signed(row["delta_ap"]), confidence(row),
              "<0.001" if float(row["p_holm"]) < .001 else fmt(row["p_holm"], 3)) for row in contrasts],
            (164, 35, 56, 106, 57), "Paired AP changes. Holm (1979) adjustment is applied within the matched-model and "
            "supplementary contrast families. Intervals use the Nadeau–Bengio correction (2003).")
    p.add("The 30-pair analysis compares the same held-out products under splits seeded 42, 43 and 44. "
          "Intervals reflect dependent training sets and cannot establish equivalence. The one-fold display of "
          "pattern support is descriptive. Two common unrestricted patterns have very high support, while the "
          "most enriched patterns can reflect historical low counts already captured by context.")
    blend_gap = effects(contrasts, "blend", "cat_text")
    p.add(f"The rank blend changes AP by {signed(blend_gap['delta_ap'])} over CatBoost text "
          f"(Holm p = {fmt(blend_gap['p_holm'])}). Deploying the blend would require both classifiers and batch ranks. "
          "The simpler Logistic deployment can score one product at a time.")
    p.add("The unrestricted PrefixSpan effects were "
          + ", ".join(f"{label} {signed(r['delta_ap'])} {confidence(r)}"
                      for label, r in zip(("CatBoost", "XGBoost"), previous_patterns, strict=True))
          + ". The rich-sequence contrast in Table 5 uses different event tokens and measures incremental value after text.")
    pattern_one = by(current_patterns, fold=1)
    p.table(("Rich pattern", "Support", "P(RISK | match)", "Lift"),
            [(r["pattern"], percent(r["support"], 1), percent(r["risk_given_pattern"], 1), fmt(r["lift"], 2)) for r in pattern_one[:5]],
            (128, 84, 125, 79), "Training-fold sequence examples. S/L are short/long gaps, V/U verified/other, A/B same/changed variant.")
    model_names = {"text_all": "All documents", "text_four_channels": "Four word views", "text_word_char": "Word + character",
                   "text_review_level": "Review-level aggregates", "text_only": "All text views"}
    text_values = [(name, primary[key]["ap_risk"], primary[key]["roc_auc"]) for key, name in model_names.items()]
    lsa = read_rows(runs / "study_embeddings/metrics.csv")
    text_values.append(("24-dimensional latent semantic", average(lsa, "ap"), average(lsa, "roc_auc")))
    p.table(("Text-only branch", "AP", "ROC AUC"),
            [(name, fmt(ap, 4), fmt(auc, 4)) for name, ap, auc in text_values], (238, 88, 94),
            "Text representations assessed on the ten-fold cohort. Latent semantic TF-IDF projection is fitted inside each fold.")
    terms = read_rows(cv / "top_terms.csv")
    positive = [escape(r["term"]) for r in terms if float(r["coefficient"]) > 0][:5]
    negative = [escape(r["term"]) for r in terms if float(r["coefficient"]) < 0][:5]
    p.add("A separate word-vocabulary probe on training fold 1 yields positive terms "
          + ", ".join(positive) + " and negative terms " + ", ".join(negative)
          + ". These are lexical associations from a probe. Individual hash buckets do not identify unique terms.")
    ablate = read_rows(cv / "feature_ablation.csv")
    p.table(("Numeric group", "Added to base AP", "Omitted from context AP"),
            [(name.replace("_", " "),
              fmt(average(by(ablate, group=name, mode="add_in"), "ap"), 4) if by(ablate, group=name, mode="add_in") else "—",
              fmt(average(by(ablate, group=name, mode="leave_out"), "ap"), 4))
             for name in dict.fromkeys(r["group"] for r in ablate)], (159, 127, 134),
            "Logistic feature-group ablation on matched folds. Table 4 gives the corresponding base and context scores.")
    explanation = read_rows(cv / "explanations.csv")
    permutation = []
    for key, name in (("low_ratio", "Historical low share"), ("all", "All-document score")):
        values = [float(r["value"]) for r in by(explanation, feature=key, statistic="permutation_delta_ap")]
        center = mean(values)
        margin = student_t.ppf(.975, len(values)-1)*stdev(values)*np.sqrt(1/len(values) + 1/9)
        permutation.append(f"{name} {signed(center)} [{signed(center-margin)}, {signed(center+margin)}]")
    p.add("Held-out permutation AP changes (corrected 95% intervals) were " + " and ".join(permutation)
          + ". Figure 4 shows predictions after setting one feature at training quantiles. Correlated inputs and "
          "unrealistic feature combinations limit interpretation.")
    p.figure(images / "dependence.png", "Model dependence on historical low share and text score. Each line is one held-out fold.")

    p.section("5. Model Evaluation")
    p.sub("5.1 Ranking, capacity and runtime")
    p.add("Risk AP summarizes the precision–recall curve in an imbalanced population (Saito &amp; Rehmsmeier, 2015). "
          "The constant-score reference equals the prevalence. ROC AUC, RISK F1 and runtime complement ranking. "
          "A review budget selects a fixed share of the highest-ranked products per fold. Ties for capacity reporting use parent ID.")
    p.figure(images / "ranking.png", "Pooled precision–recall and cumulative gain curves for the main models.")
    p.table(("Model", "1%", "5%", "10%", "20%", "30%"),
            [(DISPLAY[name], *(f"{percent(average(by(budgets, model=name, budget=k), 'precision'), 0)}/"
                               f"{percent(average(by(budgets, model=name, budget=k), 'recall'), 0)}" for k in (1, 5, 10, 20, 30)))
             for name in FOCAL],
            (110, 61, 61, 61, 61, 61), "Precision/recall at each review budget, rounded to percentage points. Means are over test folds.")
    p.table(("Rule at 3:1", "Alert rate", "Precision", "Recall", "Cost / product"),
            [(label, percent(average(values, "alert_share"), 1), percent(average(values, "precision"), 1),
              percent(average(values, "recall"), 1), fmt(average(values, "cost"), 3))
             for label, values in ((name, by(policies, policy=name)) for name in ("half", "f2", "cost"))] +
            [(label, share, "—", "—", fmt(average(by(cost, model="cat_text", ratio=3), key), 3))
             for label, share, key in (("No alerts", "0%", "none_cost"), ("Alert all", "100%", "all_cost"),
                                       ("Random, matched budget", "Matched", "random_cost"))],
            (132, 56, 63, 63, 96), "Raw CatBoost text scores. A false negative costs three units and a false positive one.")
    p.figure(images / "cost.png", "Sensitivity to the miss/false-alert cost ratio. Thresholds are chosen on train-only out-of-fold scores.")
    p.add("The cost ratios encode operational preferences. F2 places more weight on recall and may exceed a review team's "
          "capacity. Calibration of the earlier full-feature score changed Brier only from 0.1219 to 0.1218. We report "
          "that check as a sensitivity and serve raw ranking scores in the text bundle.")
    p.table(("Text branch", "Stack/fold ms", "Fit ms", "Score ms", "Fold ms"),
            [(DISPLAY[name], fmt(primary[name]["shared_text_ms"], 0), fmt(primary[name]["fit_ms"], 0),
              fmt(primary[name]["score_ms"], 0), fmt(sum(float(primary[name][k]) for k in
              ("shared_text_ms", "fit_ms", "score_ms")), 0)) for name in ("log_text", "cat_text")],
            (120, 78, 65, 72, 85), "Mean fit and fold scoring times. Fold time here sums text stacking, fit and batch score. "
            "The shared inner search and initial corpus hashing are recorded separately.")
    p.add(f"The selected {ranking} bundle's warm one-product median and p95 were "
          f"{fmt(lat['warm_prediction_median_ms'],2)} and {fmt(lat['warm_prediction_p95_ms'],2)} ms across 40 trials "
          "after five warm-ups. This includes validation, text vectorization, all numeric features and model scoring. "
          "Model load is reported separately in the latency artifact.")

    p.sub("5.2 Error analysis")
    sliced = read_rows(cv / "slices.csv")
    p.table(("Low count", "n", "RISK", "AP lift", "Recall at 0.5", "P@5%"),
            [(key, f"{sum(int(r['n']) for r in group):,}", f"{sum(int(r['risk']) for r in group):,}", fmt(average(group, "lift"), 2),
              percent(average(group, "recall_half"), 1), percent(average(group, "precision_top5"), 1))
             for key in dict.fromkeys(r["group"] for r in by(sliced, model="cat_text"))
             for group in [by(sliced, group=key, model="cat_text")]], (73, 64, 63, 57, 86, 77),
            "CatBoost text by historical low count. Counts are pooled. Rate and ranking measures are fold means.")
    base_slice = by(sliced, model="cat_text", group="0–2")
    special = by(sliced, model="low_specialist", group="0–2")
    p.add(f"Products with few historical low ratings are difficult to flag at 0.5. Within the 0–2 stratum, "
          f"the specialist's AP was {fmt(average(special, 'ap'),4)} versus {fmt(average(base_slice, 'ap'),4)} "
          "for the general CatBoost text model. Slice-specific AP and precision at budget are more informative "
          "about this group than global AP, which is influenced by differences between low-count strata.")

    p.sub("5.3 Temporal robustness")
    temporal_values = []
    for left, right in zip(by(dates, model="cat_base"), by(dates, model="cat_text"), strict=True):
        interval = by(date_intervals, year=left["year"], candidate="cat_text", reference="cat_base")[0]
        temporal_values.append((left["year"], right["test"], percent(right["risk_prevalence"], 1),
                                f"{fmt(left['ap_risk'])}/{fmt(right['ap_risk'])}",
                                f"{fmt(left['ap_normalized'])}/{fmt(right['ap_normalized'])}",
                                f"{fmt(left['ap_lift'],2)}/{fmt(right['ap_lift'],2)}",
                                f"[{signed(interval['lower'],3)}, {signed(interval['upper'],3)}]"))
    p.table(("Cutoff", "Test n", "Prev.", "Raw AP", "Norm. AP", "Lift", "Delta 95% CI"), temporal_values,
            (47, 44, 51, 58, 63, 58, 103),
            "Forward holdouts (base/text in paired columns). Training labels are known before the cutoff and test decisions occur on or after it. "
            "Normalized AP is (AP − prevalence)/(1 − prevalence). Lift is AP/prevalence. Confidence intervals are "
            "paired test-product bootstraps.")
    recent = by(dates, year=2021, model="cat_decay")[0]
    with_time = by(dates, year=2021, model="cat_with_time")[0]
    with_metadata = by(dates, year=2021, model="cat_catalog")[0]
    cleared = sum(float(r["lower"]) > 0 for r in by(date_intervals, candidate="cat_text", reference="cat_base"))
    p.add(f"The unadjusted interval for text versus base is above zero at {cleared} of five cutoffs. "
          f"At the 2021 cutoff, text-model AP was {fmt(by(dates, year=2021, model='cat_text')[0]['ap_risk'],4)}. "
          f"Recency weights gave {fmt(recent['ap_risk'],4)}, a decision-date feature gave {fmt(with_time['ap_risk'],4)}, "
          f"and optional store/category encodings gave {fmt(with_metadata['ap_risk'],4)}. The archived table includes "
          "all years and each condition's raw and normalized results. Snapshot categories are smoothed target "
          "encodings learned from train data. Unseen levels receive the train prior.")
    p.add(f"In a separate five-fold proxy-family split, learned title clusters were kept intact. "
          f"Mean AP was {fmt(average(by(grouped, model='cat_base'), 'ap_risk'),4)} for base and "
          f"{fmt(average(by(grouped, model='cat_text'), 'ap_risk'),4)} for text. Title clusters can separate some "
          "similar products, though they are an imperfect proxy for shared brands and product lines.")

    p.sub("5.4 Selection bias")
    delay = read_json(runs / "revision_diagnostics/cohort_profile.json")
    shift = read_rows(runs / "revision_diagnostics/unlabeled_shift.csv")
    span = by(shift, measure="span_days")[0]
    score = by(shift, measure="score_fit_on_labeled")[0]
    p.add(f"The median time from the tenth to fifteenth review was {fmt(delay['outcome_delay_days_median'],0)} days "
          f"and the 90th percentile was {fmt(delay['outcome_delay_days_p90'],0)} days. An outcome horizon measured in reviews "
          "therefore represents a variable span of calendar time.")
    p.add(f"Only {percent(size/profile['products_total'],1)} of parents are in the fully labeled cohort. "
          f"The {delay['n_unlabeled']:,} ordered histories with 10–14 reviews spanned a median "
          f"{fmt(span['unlabeled_median'],0)} days, versus {fmt(span['labeled_median'],0)} in the labeled cohort. "
          f"An archived history-only fit gave median scores {fmt(score['unlabeled_median'])} and {fmt(score['labeled_median'])} "
          "respectively. These descriptive scores do not estimate test accuracy in the partially labeled population. "
          f"The partial-label experiment adds {fit['partial_labels']:,} training parents with 1–4 later ratings and preserves "
          "the fully labeled test sets.")

    p.sub("5.5 Sensitivity to label definition")
    observed = [("Count regression, 0–5", "count_0_to_5"), ("Three low out of 10", "risk_10"), ("Two low within 180 days", "risk_180")]
    alt = read_rows(runs / "revision_cv/alternate_outcomes.csv")
    p.table(("Endpoint", "Test products", "Prevalence", "Raw AP", "Norm. AP"),
            [(name, f"{sum(int(row['n_test']) for row in subset):,}", percent(average(subset, "prevalence"), 1),
              fmt(average(subset, "ap")), fmt(mean((float(r["ap"])-float(r["prevalence"]))/(1-float(r["prevalence"])) for r in subset)))
             for name, key in observed for subset in [by(alt, label=key)]], (126, 76, 78, 64, 72),
            "Outcome sensitivity using the context features. Count regression uses CatBoost squared error. Alternate binary targets "
            "use CatBoost classification. Count regression AP evaluates the main binary label.")
    prior = read_json(cv / "oracle.json")
    p.add(f"For the common endpoint, binomial loss uses all observed low and non-low outcomes. The text variant reaches "
          f"{fmt(primary['binomial_text']['ap_risk'],4)} AP. The base count model changes from "
          f"{fmt(primary['binomial_base']['ap_risk'],4)} to {fmt(primary['binomial_partial']['ap_risk'],4)} when "
          "partially observed training products are added. The beta-binomial baseline with a fixed prior is monotone in low "
          "count and ranks products exactly as low share. A five-category Dirichlet-smoothed ordinal score is a separate baseline "
          f"(AP {fmt(primary['ordinal_prior']['ap_risk'],4)}).")
    p.add(f"The joint historical/future beta-binomial prior fit gives alpha {fmt(prior['alpha'],3)} and beta {fmt(prior['beta'],3)}. "
          f"A latent-risk oracle simulated under this fit has mean AP {fmt(prior['mean_ap'],3)} "
          f"(simulation percentiles {fmt(prior['simulation_interval'][0],3)}–{fmt(prior['simulation_interval'][1],3)}). "
          "This conditional illustration assumes independent review outcomes given product risk.")

    p.section("6. Conclusions")
    p.add(f"<b>RQ1.</b> The text-input CatBoost–Logistic paired difference is {signed(methods_gap['delta_ap'])} "
          f"with corrected interval {confidence(methods_gap)}. The selection rule requires a CatBoost point gain of 0.003 or more "
          f"and a strictly positive lower interval bound to prefer it. It selected {ranking}.")
    p.add(f"<b>RQ2.</b> Text contributes {signed(text_gap['delta_ap'])} AP over context. "
          f"Adding the enriched sequences after text yields {signed(seq_gap['delta_ap'])} with interval {confidence(seq_gap)}. "
          f"The numeric context block changes mean CatBoost AP by "
          f"{signed(average(by(cv_summary, model='cat_context'), 'ap_risk') - average(by(cv_summary, model='cat_base'), 'ap_risk'))}. "
          "The unrestricted sequence contrasts across 30 pairs also both include zero. Pattern mining serves as a "
          "descriptive tool. Text contributions vary across forward cutoffs, so results from randomly mixed periods are incomplete evidence for later deployment.")
    p.add(f"<b>RQ3.</b> Reviewing 5% of products ranked by {ranking} yields "
          f"{percent(average(best_5,'precision'),1)} precision and {percent(average(best_5,'recall'),1)} recall. "
          f"The CatBoost text cost policy spends {fmt(average(by(policies,policy='cost'),'cost'),3)} units per product "
          f"at the 3:1 assumption, versus {fmt(average(by(cost,model='cat_text',ratio=3),'none_cost'),3)} with no alerts. "
          "Capacity and modeled error costs should guide threshold choice.")
    p.sub("Threats to validity and lessons")
    p.add("Selection on observing fifteen reviews, a single category, time drift and imperfect proxies for shared product "
          "families limit generalization. The outcome is a rating pattern rather than a verified defect. Ratings within "
          "a product may be dependent. Cost ratios express hypothetical preferences. Snapshot fields may differ from "
          "what was available at review ten. Matched predictors, fold-local stacking and temporal checks isolate "
          "sources of signal more clearly than a comparison with a single tree. Further work could collect decision-time "
          "catalog versions and validate workload and cost assumptions prospectively.")

    p.section("7. References")
    selected_refs = [row for row in REFERENCES if row[0].startswith(("Hall,", "Hou,", "Nadeau,", "Pei,", "Prokhorenkova,", "Quinlan,",
                                                                   "Saito,", "University of Waikato."))]
    for entry, url in sorted((*selected_refs, *STUDY_REFERENCES)):
        p.add(f'{escape(entry)}<br/><link href="{url}" color="#173e76">{escape(url)}</link>', "reference")
    p.add(f"Dataset revision <b>{escape(str(read_json(data / 'source_manifest.json')['revision']))}</b>. "
          "The source manifest records the download location and checksums.", "note")

    p.section("Appendix A. Commands and inference")
    p.add("Run from code/. Windows verification used a 64-bit JDK 17 and Python 3.11. The project README specifies "
          "the environment, optional raw extraction and study runners. Use a new destination for each evaluation. "
          "Unix launcher instructions require platform-specific validation.")
    p.code(r'.\run.cmd evaluate-split --input-format arff `' + "\n"
           r'  --train runs\experiment_01\fold_01\train_base.arff `' + "\n"
           r'  --test runs\experiment_01\fold_01\test_base.arff --out runs\demo_rel' + "\n"
           r'$fold = (Resolve-Path .\runs\experiment_01\fold_01).Path' + "\n"
           r'.\run.cmd evaluate-split --input-format arff `' + "\n"
           r'  --train (Join-Path $fold "train_base.arff") `' + "\n"
           r'  --test (Join-Path $fold "test_base.arff") --out runs\demo_abs' + "\n"
           r'.\.venv\Scripts\python.exe study_model.py predict --policy cost')
    p.add("The archived Windows check recorded matching results for 1,787 ARFF and 8,935 product-format predictions with "
          "relative and absolute paths. The figure and metric artifacts are available with the project.")
    p.add("The trained bundle provides <b>CATBOOST_TEXT.cbm</b>, <b>LOGISTIC_TEXT.joblib</b>, "
          "<b>REVIEW_TEXT_STACK.joblib</b> and metadata with model and threshold provenance. Check the stored SHA-256 "
          "before loading model data. The ARFF training workflow exports DECISIONTREE.model under runs/study_weka "
          "with its header and score examples. Use study_weka.py --predict data/demo_history.json to score with this tree.")
    p.table(("Field", "Type and interpretation"), [
        ("parent_asin", "Nonempty string shared by ten reviews."),
        ("asin, user_id", "Nonempty variant and reviewer strings."),
        ("rating, timestamp", "Integer stars from 1 to 5 and strictly increasing UTC Unix milliseconds."),
        ("title, text", "Optional review headline and body strings. Missing text is treated as empty."),
        ("verified_purchase", "Optional Boolean flag. Missing values are marked unknown."),
    ], (136, 284), "JSON input schema. Pass an array of exactly ten records. data/demo_text_history.json contains a runnable synthetic example.")
    demo = read_json(code / "data/demo_text_history.json")
    display_json = []
    for row in demo:
        keys = list(row)
        chunks = [json.dumps({k: row[k] for k in keys[start:end]}, ensure_ascii=True, separators=(",", ":"))[1:-1]
                  for start, end in ((0, 4), (4, 6), (6, len(keys)))]
        display_json.append("  {" + ",\n   ".join(chunks) + "}")
    keep(p, lambda: p.code("[\n" + ",\n".join(display_json) + "\n]"))
    sample = lat["example"]
    p.add(f"The ten-record synthetic demo yields {fmt(sample['p_risk'],4)} for {ranking}. "
          f"The stored cost threshold is {fmt(sample['threshold'],4)} and the decision is {escape(sample['predicted_label'])}. "
          "The full input file includes synthetic IDs, timestamps, review texts and verified flags.", "note")
    p.section("Appendix B. Additional comparisons")
    neural = read_rows(runs / "neural_comparison/summary.csv")
    rich_history = next(r for r in neural if r["model"] == "cnn1d_history")
    p.add(f"Conv1D reaches AP {fmt(rich_history['ap_risk_mean'],4)} in the historical rating/gap comparison. "
          "This auxiliary arm uses a sequence neural network on ratings and timestamps. The fitted text bundle uses "
          "separately evaluated document and individual-review text features. Both sets of artifacts remain available.")
    p.build(output, title)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--code", type=Path, default=ROOT)
    cli.add_argument("--output", type=Path, default=ROOT.parent / "report.pdf")
    args = cli.parse_args()
    report(args.code, args.output)
