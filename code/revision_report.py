"""Build the paper-style report from the complete revision runs."""
import argparse
from collections import defaultdict
from html import escape
from itertools import product
from pathlib import Path
import re
from statistics import mean

from reportlab.lib.pagesizes import letter
from reportlab.platypus import Image, KeepTogether, Paragraph, Preformatted, SimpleDocTemplate, Table, TableStyle

from build_report import INK, MEMBERS, WIDTH, fmt, percent, rows, read_json, setup_fonts, small_caps
from data_io import read_products

ROOT = Path(__file__).resolve().parent
REPOSITORY_URL = "https://github.com/dumami250015/EarlyWarningOfLowRatingsInAmazonAppliances-DataMining.git"
DISPLAY = {
    "j48": "J48", "j48_laplace": "J48 + Laplace", "reptree": "REPTree", "random_forest": "RandomForest",
    "logistic": "Logistic", "naive_bayes": "NaiveBayes", "adaboost": "AdaBoostM1", "logitboost": "LogitBoost",
    "catboost": "CatBoost", "xgboost": "XGBoost", "catboost_prefixspan": "CatBoost + PrefixSpan",
    "xgboost_prefixspan": "XGBoost + PrefixSpan", "cat_base": "CatBoost base", "cat_history": "History",
    "cat_context": "Context", "cat_sequence": "Context + sequences", "cat_text": "Context + text",
    "cat_full": "Context + text + sequences", "cat_full_calibrated": "Sigmoid / 0.5", "cat_full_f2": "Sigmoid / F2",
    "cat_full_cost": "Sigmoid / cost", "cat_tuned_full": "Tuned full", "beta_binomial": "Beta-Binomial",
    "low_ratio": "Low share", "inverse_mean": "Inverse mean", "xgb_monotone": "Monotone XGBoost",
    "count_0_to_5": "Count (0-5)", "risk_10": "3 low / 10", "risk_180": "2 low / 180 days",
    "mlp": "MLP", "mlp_prefixspan": "MLP + PrefixSpan", "mlp_history": "MLP (history)",
    "cnn1d_history": "Conv1D (history)", "catboost_history": "CatBoost (history)", "xgboost_history": "XGBoost (history)",
}
REFERENCES = (
    ("Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. KDD, 785-794.",
     "https://doi.org/10.1145/2939672.2939785"),
    ("Hall, M., Frank, E., Holmes, G., Pfahringer, B., Reutemann, P., & Witten, I. H. (2009). "
     "The WEKA data mining software: An update. SIGKDD Explorations, 11(1), 10-18.",
     "https://doi.org/10.1145/1656274.1656278"),
    ("Hou, Y., Li, J., Fu, X., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). Bridging language and items "
     "for retrieval and recommendation. arXiv:2403.03952v1.", "https://arxiv.org/abs/2403.03952v1"),
    ("JPype developers. (2026). JPype 1.6.0 project documentation. Accessed December 4, 2026.",
     "https://pypi.org/project/JPype1/1.6.0/"),
    ("Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. Machine Learning, 52, 239-281.",
     "https://doi.org/10.1023/A:1024068626366"),
    ("Pei, J., Han, J., Mortazavi-Asl, B., Wang, J., Pinto, H., Chen, Q., Dayal, U., & Hsu, M.-C. (2004). "
     "Mining sequential patterns by pattern-growth: The PrefixSpan approach. IEEE TKDE, 16(11), 1424-1440.",
     "https://doi.org/10.1109/TKDE.2004.77"),
    ("Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). "
     "CatBoost: Unbiased boosting with categorical features. NeurIPS 31.", "https://arxiv.org/abs/1706.09516"),
    ("PyTorch developers. (2026). PyTorch 2.7 Conv1d documentation. Accessed December 4, 2026.",
     "https://docs.pytorch.org/docs/2.7/generated/torch.nn.Conv1d.html"),
    ("Quinlan, J. R. (1993). C4.5: Programs for Machine Learning. Morgan Kaufmann.",
     "https://www.educate.elsevier.com/book/details/9780080500584"),
    ("Reutemann, P. (2026). python-weka-wrapper3, version 0.3.3. Accessed December 4, 2026.",
     "https://pypi.org/project/python-weka-wrapper3/0.3.3/"),
    ("Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot "
     "when evaluating binary classifiers on imbalanced datasets. PLOS ONE, 10(3), e0118432.",
     "https://doi.org/10.1371/journal.pone.0118432"),
    ("scikit-learn developers. (2026). Probability calibration, scikit-learn user guide. Accessed December 4, 2026.",
     "https://scikit-learn.org/stable/modules/calibration.html"),
    ("University of Waikato. (2026). Weka J48 API, Weka 3.9.7 used in this study. Accessed December 4, 2026.",
     "https://weka.sourceforge.io/doc.dev/weka/classifiers/trees/J48.html"),
)


class Paper:
    width = WIDTH

    def __init__(self):
        self.story = []
        self.styles = setup_fonts()
        self.tables = 0
        self.figures = 0

    def add(self, value, kind="body"):
        self.story.append(Paragraph(value, self.styles[kind]))

    def section(self, value):
        self.add(small_caps(value, 10), "title")

    def sub(self, value):
        self.add(value, "sub")

    def table(self, headers, values, weights, caption, highlight_row=None):
        self.tables += 1
        self.add(f"<b>Table {self.tables}.</b> {caption}", "table_caption")
        matrix = [[Paragraph(escape(str(cell)), self.styles[style]) for cell in row]
                  for row, style in [(headers, "header"), *((row, "header" if i == highlight_row else "cell")
                                                           for i, row in enumerate(values))]]
        table = Table(matrix, colWidths=[self.width * weight / sum(weights) for weight in weights], repeatRows=1,
                      hAlign="LEFT", spaceAfter=7)
        table.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), .7, INK),
                                   ("LINEBELOW", (0, 0), (-1, 0), .4, INK),
                                   ("LINEBELOW", (0, -1), (-1, -1), .7, INK),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("TOPPADDING", (0, 0), (-1, -1), 2),
                                   ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
        self.story.append(table)

    def figure(self, path, caption):
        self.figures += 1
        image = Image(str(path))
        image.drawHeight *= self.width / image.drawWidth
        image.drawWidth = self.width
        self.story.append(KeepTogether([image, Paragraph(f"<b>Figure {self.figures}.</b> {caption}", self.styles["chart"])]))

    def code(self, value):
        self.story.append(Preformatted(value, self.styles["code"]))

    def build(self, output, title):
        margin = (letter[0] - self.width - 12) / 2
        def page(canvas, doc):
            canvas.setFont("ReportText", 9)
            canvas.setStrokeColor(INK)
            canvas.drawString(margin + 6, letter[1] - 41, "Data Mining Project Report | IT160IU | Fall 2026")
            canvas.line(margin + 6, letter[1] - 46, margin + 6 + self.width, letter[1] - 46)
            canvas.drawCentredString(letter[0] / 2, 30, str(doc.page))

        doc = SimpleDocTemplate(str(output), pagesize=letter, leftMargin=margin, rightMargin=margin,
                                topMargin=60, bottomMargin=47, title=title,
                                author=", ".join(name for name, _ in MEMBERS))
        doc.build(self.story, onFirstPage=page, onLaterPages=page)


def display(name):
    return DISPLAY.get(name, name)


def report(code, output):
    run = code / "runs"
    cv, weka, diagnostics = (run / name for name in ("revision_cv", "revision_weka", "revision_diagnostics"))
    info, weka_info = read_json(cv / "run_info.json"), read_json(weka / "run_info.json")
    original = run / "experiment_01"
    original_info = read_json(original / "run_info.json")
    if not (info["complete"] and info["repeats"] == 3 and weka_info["complete"]
            and info["folds_sha256"] == weka_info["folds_sha256"] == original_info["folds_sha256"]):
        raise ValueError("The report requires complete runs on the locked folds")
    data = code / "data/prepared"
    profile = read_json(data / "data_profile.json")
    if read_json(diagnostics / "cohort_profile.json")["products_sha256"] != profile["products_sha256"]:
        raise ValueError("Diagnostic cohort and data profile disagree")
    for name in ("verification", "clean_install"):
        if read_json(run / f"{name}.json")["status"] != "passed":
            raise ValueError(f"Verification missing: {name}")
    package_path = run / "revision_package_verification.json"
    package = read_json(package_path) if package_path.is_file() else None
    cohort = read_json(diagnostics / "cohort_profile.json")
    legacy = {row["model"]: row for row in rows(original / "summary.csv")}
    tuned = {row["model"]: row for row in rows(run / "experiment_tuned/summary.csv")}
    baseline = {row["model"]: row for row in rows(weka / "summary.csv")}
    cv_summary = rows(cv / "summary.csv")
    primary = {row["model"]: row for row in cv_summary if row["repeat"] == "1"}
    intervals = rows(cv / "paired_intervals.csv")
    old_intervals = rows(run / "revision_legacy/paired_intervals.csv")
    full_delta = next(row for row in intervals if row["candidate"] == "cat_full" and row["reference"] == "cat_base")
    text_delta = next(row for row in intervals if row["candidate"] == "cat_text" and row["reference"] == "cat_context")
    tuned_rows = rows(cv / "inner_search.csv")
    pattern_rows = [row for row in rows(cv / "patterns.csv") if row["fold"] == "1"]
    fixed, f2 = primary["cat_full"], primary["cat_full_f2"]
    best_weka = max(baseline, key=lambda key: float(baseline[key]["ap_risk"]))
    size, risk = int(profile["products_used"]), int(profile["risk_count"])
    title = "Early Warning of Low Ratings in Amazon Appliances"
    p = Paper()
    p.add(small_caps(title, 18), "cover")
    authors = [Paragraph(f"<b>{escape(name)}</b><br/>{student_id}", p.styles["author"]) for name, student_id in MEMBERS]
    p.story.append(Table([authors], colWidths=[WIDTH / 3] * 3, hAlign="LEFT",
                         style=[("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    p.add("ABSTRACT", "abstract_head")
    p.add(f"We predict whether at least two of the next five reviews will give an Amazon Appliances parent product one or two "
          f"stars. Only the first ten reviews supply predictors. Among {size:,} eligible products, {risk:,} were positive "
          f"({percent(risk / size)}). On the same ten folds, J48 achieved AP {fmt(baseline['j48']['ap_risk'], 4)}, "
          f"Weka {display(best_weka)} {fmt(baseline[best_weka]['ap_risk'], 4)}, and fixed CatBoost with all new inputs "
          f"{fmt(fixed['ap_risk'], 4)}. Across three paired repeats, the change from base to full CatBoost was "
          f"{fmt(full_delta['delta_ap'], 4)} (corrected 95% CI [{fmt(full_delta['ci_low'], 4)}, "
          f"{fmt(full_delta['ci_high'], 4)}]). Text contributed more than sequence features. "
          f"Selecting a threshold by F2 on training predictions changed mean recall "
          f"from {percent(fixed['recall_risk'])} to {percent(f2['recall_risk'])} and precision from "
          f"{percent(fixed['precision_risk'])} to {percent(f2['precision_risk'])}. We examine class imbalance, "
          "the utility of sequence mining, and sensitivity to calendar shift. The code is available on "
          f'<link href="{REPOSITORY_URL}" color="#173e76">GitHub</link>.', "abstract")

    p.section("1. Introduction")
    p.add("Early warning can help a marketplace triage a limited number of products for manual review. Data mining identifies "
          "recurrent structure in observed data. Supervised machine learning uses historical examples with known outcomes "
          "to score new examples. Here the outcome is a future rating pattern, which may reflect many causes.")
    p.add("We build a framework for data cleaning, classification, sequential pattern mining and held-out evaluation. "
          "Using Amazon Reviews'23 (Hou et al., 2024), we ask <b>RQ1</b> how strong CatBoost is against simple and Weka "
          "baselines on the same predictors, <b>RQ2</b> which additional review inputs improve ranking, and <b>RQ3</b> "
          "how many risks a triage rule captures at a given cost or review budget.")

    p.section("2. Data Pre-Processing")
    p.sub("2.1 Raw Data Overview")
    dates = profile["clean_timestamp_range_utc"]
    p.add(f"The pinned Appliances file contains {profile['raw_rows']:,} review rows and ten fields, described in Table 1. "
          f"Valid review times range from {dates[0][:10]} to {dates[1][:10]} UTC. The raw SHA-256 and source revision are "
          "recorded in source_manifest.json. Figure 1 summarizes the rating distribution, timing and cohort composition.")
    p.table(("Field(s)", "Use and justification"), [
        ("rating, timestamp", "Validate stars and time. Order reviews and form observed features and future labels."),
        ("parent_asin, asin, user_id", "Group and deduplicate. Use variant and reviewer counts, omit raw IDs as predictors."),
        ("title, text", "First ten reviews only. Use length features and a fold-local TF-IDF score."),
        ("verified_purchase", "Aggregate historical flags and their availability."),
        ("helpful_vote", "Omit because the vote count lacks an as-of timestamp."),
        ("images", "Omit because the experiment models text, sequence and structured attributes."),
    ], (130, 290), "Ten raw review fields and their roles. Catalog snapshots were excluded because historical versions were unavailable.")
    p.sub("2.2 Data Cleaning Process")
    p.add(f"Check for malformed JSON, missing identifiers, invalid stars and timestamps. The pinned source had "
          f"{profile['invalid_json']} malformed rows and {profile['missing_id']} missing-ID rows. Deduplicate by parent, "
          "UTC timestamp, variant, reviewer and rating. Preserve valid extreme values. A one-star rating represents "
          "the signal of interest and an unusually long interval can reflect slow review accrual. Exclude ties that "
          "make historical or outcome order ambiguous, including equal timestamps at reviews 15 and 16.")
    p.table(("Processing stage", "Review rows", "Parent products"), [
        ("Source reviewed", f"{profile['raw_rows']:,}", "—"),
        ("Duplicates removed", f"{profile['duplicates_removed']:,}", "—"),
        ("After validation and deduplication", f"{profile['clean_reviews']:,}", f"{profile['products_total']:,}"),
        ("Excluded for fewer than 15 valid reviews", "—", f"{profile['products_under_15']:,}"),
        ("Excluded for ambiguous review order", "—", f"{profile['products_tied_timestamp']:,}"),
        ("Labeled evaluation cohort", "—", f"{size:,}"),
    ], (220, 94, 106), "Cleaning and eligibility from raw reviews to labeled parent products.")
    p.add(f"The eligible set contains {size-risk:,} NORMAL ({percent((size-risk)/size)}) and {risk:,} RISK "
          f"({percent(risk/size)}) products. These class shares are computed after the eligibility filter.", "note")
    p.figure(diagnostics / "eda.png", "Exploratory analysis of valid reviews and eligible products. "
             "The timing panels use a log transform for visibility. Annual product prevalence is shown for years with at least 20 eligible products.")
    p.sub("2.3 Data Transformation")
    examples = read_products(data / "products.csv.gz")[:5]
    p.add("Reviews 1-10 define six base predictors (mean stars, low/mid/high shares, latest stars and elapsed days). "
          "Reviews 11-15 determine the future low count. At least two low ratings imply RISK. For example, a future "
          "window [4, 2, 5, 1, 4] is RISK. The ten observed ratings and timestamps, future count and label form the "
          "five-column cleaned table. Table 3 shows five actual rows with timestamps omitted for space.")
    p.table(("Parent ID", "First 10 ratings", "Future low", "Label"),
            [(item.parent_asin, " ".join(map(str, item.history.ratings)), item.future_low_count, item.label)
             for item in examples], (104, 150, 80, 74), "Example rows from the cleaned product table.")
    p.add(f"For example, {examples[0].parent_asin} has first and tenth UTC timestamps "
          f"{examples[0].history.timestamps_ms[0]} and {examples[0].history.timestamps_ms[-1]} milliseconds since the Unix epoch.", "note")
    p.add("The added numeric features summarize dispersion, recent averages, low runs, recency and time gaps. "
          "Context adds distinct variant/reviewer counts, dominant-variant share, verified flags and log text lengths. "
          "The three rating shares sum to one (Figure 1f). The Python logistic baseline drops the high share and "
          "standardizes its inputs within each training fold. Tree models receive original-scale numeric inputs. "
          "No rare valid ratings are clipped. Train-only selection of sequence columns and TF-IDF terms is described in Section 4.")
    p.figure(diagnostics / "cohort_distributions.png", "Eligible product features by label, observed RISK share by historical low count, "
             "and class prevalence. Boxplots omit the individual outlier markers for readability; the data still include these observations.")

    p.section("3. Classification/Prediction Algorithm")
    p.sub("3.1 Model Selection")
    p.add(f"J48 implements C4.5 (Quinlan, 1993) and provides the reference tree in Weka (Hall et al., 2009). "
          f"Table 4 screens eight Weka configurations on the same six features and folds. {display(best_weka)} "
          f"has the strongest observed Weka AP. The screening set was also used to describe performance, so "
          "the maximum has selection uncertainty. Separately, low-share, inverse mean, Beta-Binomial and Python "
          "logistic baselines help isolate what a more complex model adds.")
    p.sub("3.2 Implementation Process")
    env = weka_info["environment"]
    p.add(f"Python {env['python']} calls Weka {env['weka']} through python-weka-wrapper3 0.3.3 and JPype 1.6.0 "
          f"(Reutemann, 2026; JPype developers, 2026). The screening ran on Java {env['java']} with a 512 MiB JVM heap. "
          "The loader checks header equality and nominal class order. Test scoring uses instances with the class masked. "
          "J48 used pruning confidence 0.25 and minimum two instances per leaf (University of Waikato, 2026).")
    p.code("@RELATION appliance_review_risk\n@ATTRIBUTE mean_rating NUMERIC\n@ATTRIBUTE low_ratio NUMERIC\n"
           "@ATTRIBUTE neutral_ratio NUMERIC\n@ATTRIBUTE high_ratio NUMERIC\n@ATTRIBUTE last_rating NUMERIC\n"
           "@ATTRIBUTE span_days NUMERIC\n@ATTRIBUTE class {NORMAL,RISK}\n@DATA")
    tree = (weka / "j48_fold_01.txt").read_text(encoding="utf-8")
    leaves = re.search(r"Number of Leaves\s*:\s*(\d+)", tree)[1]
    depth = max(line.count("|") + 1 for line in tree.splitlines() if ":" in line and ("NORMAL" in line or "RISK" in line))
    root = next(line for line in tree.splitlines() if "<=" in line).strip()
    p.add(f"The first fitted J48 tree has {leaves} leaves and maximum root-to-leaf depth {depth} edges. "
          f"Its first split is <b>{escape(root.split(':')[0])}</b>. J48 produced relatively few distinct scores "
          "on held-out products. Ties can constrain ranking resolution, although the screen does not isolate how much "
          "of the observed AP gap comes from ties.")
    p.sub("3.3 Results")
    p.table(("Weka model", "AP", "Accuracy", "Prec.", "Recall", "F1+", "Fit ms"),
            [(display(name), fmt(row["ap_risk"], 4), percent(row["accuracy"], 1), percent(row["precision_risk"], 1),
              percent(row["recall_risk"], 1), fmt(row["f1_risk"]), fmt(row["fit_ms"], 0)) for name, row in baseline.items()],
            (118, 45, 58, 50, 55, 44, 50), "Weka means over the original ten folds. Classification uses threshold 0.5.")

    p.section("4. Improvement of Results")
    p.sub("4.1 Methodology")
    p.add("CatBoost and XGBoost fit ensembles of trees to binary log loss and can capture nonlinear interactions among "
          "tabular features (Prokhorenkova et al., 2018; Chen &amp; Guestrin, 2016). Fixed settings use 300 trees, "
          "depth 4, learning rate 0.05 and two requested CPU threads. The original base models run on the same six "
          "features; the richer ablations add history, context, text scores, sequence features or both.")
    p.add("The original PrefixSpan projects suffixes to find length-2/3 low/mid/high subsequences with 5% support "
          "(Pei et al., 2004). Gaps are unrestricted; LL therefore duplicates a threshold on the historical count. "
          "The constrained variant projects contiguous extensions over the last five events with five star levels and "
          "a short/long gap flag (short means at most seven days). It retains up to twelve train-only patterns with "
          "at least 1% support, ranked by mutual information, and uses occurrence count and most recent match endpoint. "
          "Table 5 gives fold-1 examples. Lift divides the risk fraction among matching products by overall training prevalence.")
    p.add("The text model uses TF-IDF unigrams and bigrams from the first ten reviews. Stateless hashing maps tokens into "
          "65,536 columns; inverse document frequencies are fitted only on the training split. Logistic regression produces out-of-fold "
          "training scores. A text model fitted on the current training split scores its held-out products. This procedure is "
          "repeated within inner fits used for calibration and tuning. Vote counts, full-life star and review totals, and "
          "unversioned catalog attributes are excluded because they lack a reliable as-of value. Title/text and verified flags "
          "are assumed to reflect the review at observation time. The separate neural comparisons are in Appendix B.")
    p.table(("Pattern", "Support", "Risk | match", "Lift"),
            [(row["pattern"], percent(row["support"], 1), percent(row["risk_given_pattern"], 1), fmt(row["lift"], 2))
             for row in pattern_rows[:10]], (141, 80, 105, 74), "Highest-ranked new sequence features on the first training fold. S and L denote short and long gaps.")
    p.sub("4.2 Comparison of Results")
    p.table(("Model or addition", "AP", "AP SD", "Accuracy", "F1+", "ROC-AUC"),
            [(f"Python {display(name)}" if name == "logistic" else display(name),
              fmt(row["ap_risk"], 4), fmt(row["ap_sd"], 4), percent(row["accuracy"], 1),
              fmt(row["f1_risk"]), fmt(row["roc_auc"]))
             for name, row in primary.items() if name not in ("cat_full_f2", "cat_full_cost", "cat_full_calibrated")],
            (158, 48, 50, 57, 45, 62), "Original-fold evaluation of additional models and ablations at 0.5.")
    p.figure(diagnostics / "ablation.png", "Fixed CatBoost ablations on the same ten outer folds.")
    p.add("Table 6 and Figure 3 compare ablations on the same folds. The Beta-Binomial baseline integrates the five-review "
          "future tail over the product's posterior low-rating rate. A regularized, monotone XGBoost variant uses "
          "mean and low-rating share constraints on the base features. The full CatBoost search compares "
          "four inner-fold configurations with regularization, weighting and early stopping. "
          f"There are {len(tuned_rows)} candidate-fold summaries. The outer test does not set the iteration count.")
    original_delta = float(tuned["catboost_prefixspan"]["ap_risk_mean"]) - float(tuned["catboost"]["ap_risk_mean"])
    p.add(f"The original fixed CatBoost sequence contrast was +0.0003 AP. Under its original shared-parameter nested search, "
          f"it changed by {original_delta:+.4f}, from {fmt(tuned['catboost']['ap_risk_mean'], 4)} to "
          f"{fmt(tuned['catboost_prefixspan']['ap_risk_mean'], 4)}. Figure 4 shows the original five curves, and Table 7 "
          "tests the original sequence contrast alongside the revised ablations over repeated splits.")
    p.figure(diagnostics / "legacy_precision_recall.png",
             "Pooled held-out precision-recall curves for the five original configurations. Dashed line marks prevalence.")
    pairs = [*intervals, *old_intervals]
    p.table(("Candidate vs reference", "Pairs", "Delta AP", "Corrected 95% CI", "Holm p"),
            [(f"{display(row['candidate'])} vs {display(row['reference'])}", row["pairs"],
              f"{float(row['delta_ap']):+.5f}", f"[{float(row['ci_low']):+.4f}, {float(row['ci_high']):+.4f}]",
              "<0.001" if float(row["p_holm"]) < .001 else fmt(row["p_holm"], 3)) for row in pairs],
            (176, 45, 57, 99, 50),
            "Prespecified paired contrasts over 3 × 10 folds. Holm adjustment is applied separately to the six revised and two original contrasts.")
    p.add("The corrected intervals use the across-fold variance of paired differences with a test/train correction "
          "for overlapping training sets (Nadeau &amp; Bengio, 2003). A CI covering zero reflects uncertainty "
          "about the direction and size of the effect. It provides no equivalence result.")
    p.add("The full-model AP means for splits/seeds 42, 43 and 44 were "
          + ", ".join(fmt(row["ap_risk"], 4) for row in cv_summary if row["model"] == "cat_full") + ". "
          "Since both split and model seeds change, the repeat means describe their joint sensitivity.")
    p.add(f"Adding the text score to context increased mean AP by {float(text_delta['delta_ap']):+.4f} "
          f"(corrected 95% CI [{float(text_delta['ci_low']):+.4f}, {float(text_delta['ci_high']):+.4f}]). "
          "Adding constrained sequences on top of context and text had a paired interval that includes zero. "
          f"The additional nested-search sensitivity reached {fmt(primary['cat_tuned_full']['ap_risk'], 4)} on "
          "the original partition. The separately calibrated inference recipe uses the fixed full configuration.")
    importance = defaultdict(list)
    for row in rows(cv / "feature_importance.csv"):
        importance[row["feature"]].append(float(row["importance"]))
    scores = sorted(((name, sum(values) / 10) for name, values in importance.items()),
                    key=lambda item: -item[1])
    p.add("The largest mean CatBoost prediction-value-change importances in the full model were "
          + ", ".join(f"{escape(name)} ({value:.1f})" for name, value in scores[:5])
          + ". Importance measures the model's reliance under the fitted features, including correlated predictors.")

    p.section("5. Model Evaluation")
    p.sub("5.1 Performance Metrics")
    p.add("We hold one stratified product fold out at a time. The first partition reuses the archived folds. Two "
          "additional stratified partitions use seeds 43 and 44 with matching model seeds. AP summarizes the "
          "precision-recall ranking for the minority RISK class (Saito &amp; Rehmsmeier, 2015). A constant score "
          "has AP equal to prevalence. We also report ROC-AUC, accuracy, Macro-F1, positive-class F1, "
          "confusion counts, top-budget metrics and elapsed times.")
    original_metrics = rows(diagnostics / "legacy_metrics.csv")
    p.table(("Original model", "AP", "Accuracy", "Macro-F1", "F1+", "ROC AUC"),
            [(display(name), fmt(row["ap_risk_mean"], 4), percent(row["accuracy_mean"], 1),
              fmt(row["macro_f1_mean"]),
              fmt(mean(float(r["f1_risk"]) for r in original_metrics if r["model"] == (name if name == "j48" else f"legacy_{name}"))),
              fmt(mean(float(r["roc_auc"]) for r in original_metrics if r["model"] == (name if name == "j48" else f"legacy_{name}"))))
             for name, row in legacy.items()], (140, 48, 62, 61, 49, 60),
            "Fold means for the original configurations. The F1 and ROC-AUC columns are recomputed from archived predictions.")
    p.table(("Full model policy", "Alerts", "Precision", "Recall", "F1+", "Cost/n"),
            [(("Raw / 0.5" if name == "cat_full" else display(name)), percent(primary[name]["alert_share"], 1),
              percent(primary[name]["precision_risk"], 1), percent(primary[name]["recall_risk"], 1),
              fmt(primary[name]["f1_risk"]), fmt(primary[name]["cost_per_product"]))
             for name in ("cat_full", "cat_full_calibrated", "cat_full_f2", "cat_full_cost")],
            (145, 48, 63, 56, 48, 55), "Operating policies on the original held-out folds. Cost uses three units per false negative and one per false positive.")
    calibrated = primary["cat_full_calibrated"]
    p.add("Calibration and thresholds are fitted on three-fold out-of-fold scores from each outer training set. "
          "The two learned thresholds maximize F2 or minimize the specified error cost. Sigmoid calibration "
          f"changed mean Brier from {fmt(fixed['brier'], 4)} to {fmt(calibrated['brier'], 4)} "
          f"and log loss from {fmt(fixed['log_loss'], 4)} to {fmt(calibrated['log_loss'], 4)}. "
          "These scores measure probabilistic performance, with reliability shown in Figure 5 (scikit-learn developers, 2026).")
    p.add(f"The mean learned thresholds were {fmt(f2['threshold'], 3)} for F2 and "
          f"{fmt(primary['cat_full_cost']['threshold'], 3)} for the cost rule. The metrics CSV records each fold's threshold. "
          "The simulated cost is a policy assumption, not an estimate of actual marketplace costs.", "note")
    p.figure(diagnostics / "evaluation.png", "Pooled held-out PR, calibration and cumulative gain for selected models. "
             "Foldwise metrics in the tables use a different aggregation.")
    p.table(("Review budget", "Precision", "Recall", "Precision / prevalence"),
            [(f"Top {k}%", percent(fixed[f"precision_top_{k}"]), percent(fixed[f"recall_top_{k}"]),
              fmt(float(fixed[f"precision_top_{k}"]) / (risk / size), 2)) for k in (1, 5, 10)],
            (111, 87, 88, 132), "Fold-mean capacity metrics for the raw full score. Ties are ordered by parent ID.")
    weka_metrics = rows(weka / "metrics.csv")
    timing = []
    import numpy as np
    for name in ("j48", best_weka):
        selected = [r for r in weka_metrics if r["model"] == name]
        values = [float(r["batch_pipeline_ms"]) for r in selected[1:]]
        timing.append((display(name), fmt(selected[0]["batch_pipeline_ms"], 0), fmt(np.median(values), 0),
                       fmt(np.quantile(values, .95), 0), fmt(baseline[name]["fit_ms"], 0),
                       fmt(baseline[name]["predict_ms"], 0)))
    for name in ("cat_base", "cat_context", "cat_sequence", "cat_text", "cat_full", "cat_tuned_full"):
        row = primary[name]
        first = next(r for r in rows(cv / "metrics.csv") if r["model"] == name and r["fold"] == "1" and r["repeat"] == "1")
        timing.append((display(name), fmt(first["pipeline_ms"], 0), fmt(row["pipeline_median_ms"], 0),
                       fmt(row["pipeline_p95_ms"], 0), fmt(row["fit_ms"], 0), fmt(row["prediction_ms"], 0)))
    p.table(("Branch", "Fold 1", "Median", "p95", "Fit mean", "Score mean"), timing, (145, 51, 51, 49, 59, 65),
            "Milliseconds per fold. Median and p95 use folds 2-10; Weka combines archived ARFF write time with observed read, fit and prediction.")
    p.add("The machine used Windows, an Intel Core i7-4790 CPU and about 7.9 GiB usable RAM. J48 scores individual instances through a Java bridge; "
          "boosted models score batches. The full branch includes fold-local sequence and text-model fitting and the tuned branch "
          "includes inner model search. Raw extraction, one-time feature materialization and JVM startup are outside these fold totals. "
          "The timings in Table 11 are descriptive.")
    xgb_time = float(legacy["xgboost"]["fit_ms_mean"])
    delta_ms = float(legacy["xgboost_prefixspan"]["fit_ms_mean"]) - xgb_time
    delta_ap = float(legacy["xgboost_prefixspan"]["ap_risk_mean"]) - float(legacy["xgboost"]["ap_risk_mean"])
    p.add(f"In the original experiment, adding sequence flags to XGBoost increased fit time by {fmt(delta_ms, 1)} ms "
          f"({percent(delta_ms / xgb_time, 1)}) for {delta_ap:+.4f} AP. This is approximately "
          f"{fmt(delta_ap * 1000 / delta_ms, 4)} AP per added second of fit time and excludes mining.", "note")
    p.sub("5.2 Analysis of Results")
    errors = [r for r in rows(diagnostics / "errors_by_history.csv") if r["model"] == "cat_full"]
    missed_zero = int(errors[0]["fn"]) / sum(int(row["fn"]) for row in errors)
    p.table(("History low count", "Products", "True RISK", "AP", "Recall", "FN"),
            [(row["low_count_group"], row["products"], percent(row["risk_share"], 1), fmt(row["ap"], 3),
              percent(row["recall"], 1), row["fn"]) for row in errors], (120, 62, 66, 51, 70, 51),
            "Pooled held-out slices for the full model at raw threshold 0.5.")
    p.add(f"Products with no low historical reviews account for {percent(missed_zero)} of the full model's false negatives "
          "at 0.5. Table 12 stratifies the errors. A high score can follow repeated low historical ratings even when "
          "the next five ratings contain only one low score. Conversely, a strong history can precede two low ratings. "
          "The sampled case log in Appendix A provides examples; the reviews cannot verify a causal explanation.")
    p.add(f"The median time from review 10 to review 15 is {fmt(cohort['outcome_delay_days_median'], 1)} days "
          f"(90th percentile {fmt(cohort['outcome_delay_days_p90'], 1)}). The longest ten-review history spans "
          f"{fmt(cohort['max_history_span_days'], 0)} days. A prediction horizon expressed in events therefore has variable duration. "
          "The delayed outcome also creates selection bias. Only "
          f"{percent(size / profile['products_total'], 1)} of parent products have a usable label.")
    shift = [r for r in rows(diagnostics / "unlabeled_shift.csv") if r["measure"] in ("span_days", "score_fit_on_labeled")]
    p.add(f"Among {cohort['n_unlabeled']:,} products with 10-14 valid reviews and ordered histories, "
          f"median history span is {fmt(shift[0]['unlabeled_median'], 1)} days versus {fmt(shift[0]['labeled_median'], 1)} "
          f"in the labeled cohort. A history-only model fitted on the labeled cohort gave median scores "
          f"{fmt(shift[1]['unlabeled_median'])} for the unlabeled cohort and {fmt(shift[1]['labeled_median'])} in-sample "
          "for the labeled cohort. This is a descriptive shift diagnostic without an unlabeled accuracy estimate.")
    calendar = rows(run / "revision_calendar/calendar_metrics.csv")
    splits = rows(run / "revision_calendar/calendar_splits.csv")
    p.table(("Cutoff", "Test n", "Prev.", "Base AP", "Full AP", "Norm. AP", "Delta 95% CI"),
            [(split["cutoff_year"], split["test"], percent(pair[1]["risk_prevalence"], 1), fmt(pair[0]["ap_risk"]),
              fmt(pair[1]["ap_risk"]), fmt(pair[1]["ap_normalized"]),
              f"[{float(split['delta_ci_low']):+.3f}, {float(split['delta_ci_high']):+.3f}]")
             for split in splits for pair in [[r for r in calendar if r["cutoff_year"] == split["cutoff_year"]
                                               and r["model"] in ("cat_base", "cat_full")]]],
            (48, 49, 54, 55, 56, 65, 96), "Calendar evaluation. Only completed labels before the cutoff train the model. "
            "Normalized AP is (AP − prevalence)/(1 − prevalence). The bootstrap compares paired product scores.")
    p.add("The calendar tests use different and potentially overlapping cohorts. Calibration fits an earlier internal time split; "
          "raw and calibrated Brier, prevalence and AP lift are archived per cutoff. Thresholds and calibration may need "
          "re-estimation on later labeled data when deployment conditions shift.")
    alt = rows(cv / "alternate_outcomes.csv")
    p.table(("Outcome", "Total tested", "Mean prevalence", "Mean AP", "Mean MAE"),
            [(display(name), f"{sum(int(r['n_test']) for r in selected):,}",
              percent(mean(float(r["prevalence"]) for r in selected), 1), fmt(mean(float(r["ap"]) for r in selected), 4),
              fmt(mean(float(r["mae"]) for r in selected), 3) if name == "count_0_to_5" else "—")
             for name in ("count_0_to_5", "risk_10", "risk_180") for selected in [[r for r in alt if r["label"] == name]]],
            (125, 73, 91, 65, 66), "Alternative outcomes. For the count model, AP ranks the original binary outcome and MAE evaluates the count.")
    oracle = rows(diagnostics / "oracle_simulation.csv")
    delay = rows(diagnostics / "outcome_delay_quartiles.csv")
    p.add("Label sensitivity (Table 14) changes the evaluated population or target. The alternate labels start from the "
          "original eligible products. The time-window variant also requires 180 days of available calendar follow-up. "
          "Risk prevalence varies across outcome-delay quartiles "
          f"({', '.join(percent(row['risk_share'], 1) for row in delay)}). A beta-binomial simulation matches "
          f"historical mean and adjusts moment variance for the ten-review sampling noise. An oracle under its assumptions "
          f"has mean AP {min(float(r['oracle_ap']) for r in oracle):.3f} to "
          f"{max(float(r['oracle_ap']) for r in oracle):.3f} across three prior strengths. This range illustrates label "
          "variability under independent reviews and a fixed latent risk. It does not bound real-data AP.")
    p.add("Under this independent-review assumption, a product with a 20% chance of a low rating per review has "
          "about a 26% chance of at least two such ratings in five reviews. A 0.5 decision rule can therefore miss "
          "some realized risks even with an accurately estimated product-level score.", "note")

    p.section("6. Conclusions")
    p.add(f"<b>RQ1.</b> CatBoost on the base inputs achieved {fmt(primary['cat_base']['ap_risk'], 4)} AP and outperformed "
          f"J48 ({fmt(baseline['j48']['ap_risk'], 4)}), while the Weka screen found {display(best_weka)} at "
          f"{fmt(baseline[best_weka]['ap_risk'], 4)}. The evidence therefore depends on the baseline. "
          f"<b>RQ2.</b> The full feature set changed paired AP by {float(full_delta['delta_ap']):+.4f} over 30 splits. "
          f"Original and constrained sequence evidence is quantified separately in Table 7. "
          f"<b>RQ3.</b> The train-selected F2 rule found a larger share of RISK cases "
          f"({percent(f2['recall_risk'])}) than the fixed score at 0.5 ({percent(fixed['recall_risk'])}); "
          "Table 9 shows the precision and cost trade-offs.")
    sequence_effect = next(row for row in intervals if row["candidate"] == "cat_sequence")
    p.add(f"The constrained sequence contrast on top of context changed AP by {float(sequence_effect['delta_ap']):+.5f}. "
          f"Its corrected interval was [{float(sequence_effect['ci_low']):+.4f}, {float(sequence_effect['ci_high']):+.4f}]. "
          "The original, unrestricted patterns have intervals that include zero. Retaining the sequence miner satisfies "
          "the framework objective and permits an auditable comparison of both representations.")
    p.sub("Lessons Learned")
    p.add("Pairing folds and fitting feature selection, stacking, calibration and thresholds only on training data makes "
          "incremental improvements interpretable. Ranking, calibrated probability and alert policy answer different "
          "questions. A constrained sequence feature is useful only if it adds information beyond simple summaries.")
    p.sub("Limitations and Future Work")
    p.add("One category, selection on observing 15 valid reviews, unknown review edits and calendar shift limit transfer. "
          "The rating stream can be noisy or dependent; errors cannot be attributed to irreducible noise case by case. "
          "A future study could use time-versioned catalog and vote data, censoring-aware outcomes and externally validated thresholds.")

    p.section("7. References")
    for entry, url in REFERENCES:
        p.add(f'{escape(entry)} <link href="{url}">[source]</link>', "reference")
    p.section("Appendix A. Reproduction and Error Evidence")
    p.add("Run from code/. On Windows create a Python 3.11 environment and install requirements.txt. Set JAVA_HOME "
          "to a 64-bit JDK. Java 17.0.4.1 was used for the revision Weka screen, and is the lowest tested version here. "
          "On macOS/Linux use the environment's python main.py instead of run.cmd. Test platform and package versions "
          "are in the run_info JSON files. See the code README for complete commands.")
    p.table(("Operation", "Command sketch", "Expected output"), [
        ("Prepare", "run.cmd prepare --raw ... --out NEW", "Prepared products and audits"),
        ("Cross-validation", "run.cmd evaluate --products ... --folds-file ... --out NEW", "Fold predictions and metrics"),
        ("Explicit split", "run.cmd evaluate-split --train ... --test ... --out NEW", "Results for the given files"),
        ("Train", "run.cmd train --products ... --evaluation-run ... --out NEW", "Method-named binaries"),
        ("Predict", "run.cmd predict --model ... --model-dir models --input ...", "One JSON score and decision"),
    ], (72, 224, 124), "CLI operations and outputs. Arguments with ellipses take the corresponding input path.")
    p.code("\n".join((r'$fold = "runs\experiment_01\fold_01"',
                     r'.\run.cmd evaluate-split --input-format arff `',
                     r'  --train "$fold\train_base.arff" --test "$fold\test_base.arff" `',
                     r'  --out runs\demo_rel')))
    p.add("The equivalent absolute-path command passes paths resolved for both ARFF files. Archived verification "
          "reconstructs scores in both input formats. Its 1,787 ARFF and 8,935 product predictions match across path styles. "
          "Fresh-process tests reload DECISIONTREE.model, CATBOOST.cbm, CATBOOST_PREFIXSPAN.cbm, XGBOOST.ubj and "
          "XGBOOST_PREFIXSPAN.ubj. The text-and-sequence model uses CATBOOST_TEXT_SEQUENCE.cbm with a text artifact and calibration metadata.")
    if (code / "models_weka/metadata.json").exists():
        best_model = read_json(code / "models_weka/metadata.json")
        p.add(f"The Weka screen's full-cohort export is <b>{escape(best_model['file'])}</b>. Its metadata records the "
              "method, checksum and five reference scores verified after reloading.")
    if package:
        p.add(f"The lightweight ZIP was extracted to a fresh directory on the available Windows host and tested with "
              f"Python {escape(package['python'])} and Java {escape(package['java'])}. Fresh environment checks, independent "
              "process reloads and relative/absolute path results are in revision_package_verification.json.")
        sample = package["prediction_samples"].get("cat_full")
        if sample:
            p.add(f"The revised binary reload scored the synthetic product {escape(sample['parent_asin'])} at "
                  f"{fmt(sample['p_risk'], 4)} under the F2 policy (threshold {fmt(sample['threshold'], 4)}), "
                  f"yielding {escape(sample['predicted_label'])}. The demo validates inference wiring.", "note")
    sampled_errors = rows(diagnostics / "sample_errors.csv")
    p.table(("Error", "Score", "First 10 stars", "Hist. low", "Future low"),
            [(row["type"], fmt(row["score"], 3), row["historical_ratings"],
              sum(int(star) <= 2 for star in row["historical_ratings"].split()), row["future_low_count"])
             for row in sampled_errors],
            (49, 60, 175, 66, 70), "Six reproducibly sampled false negatives and six false positives from the raw full model.")
    fn = next(row for row in sampled_errors if row["type"] == "FN")
    fp = next(row for row in sampled_errors if row["type"] == "FP")
    p.add(f"The first sampled missed case scores {fmt(fn['score'], 3)} and receives "
          f"{fn['future_low_count']} low future ratings. Its historical sequence is {fn['historical_ratings']}. "
          f"The first sampled false alarm scores {fmt(fp['score'], 3)} and has historical sequence "
          f"{fp['historical_ratings']}, followed by {fp['future_low_count']} low future ratings. "
          "The observed ratings document the discrepancy without identifying a cause.", "note")
    old_patterns = rows(diagnostics / "legacy_patterns_fold_01.csv")
    discarded = sorted({"".join(tokens) for n in (2, 3) for tokens in product("HLM", repeat=n)}
                       - {row["pattern"] for row in old_patterns})
    compact = [(row["pattern"], percent(row["support"], 1), percent(row["risk_given_pattern"], 1), fmt(row["lift"], 2))
               for row in old_patterns]
    p.table(("Seq.", "Supp.", "RISK", "Lift", "Seq.", "Supp.", "RISK", "Lift"),
            [(*a, *b) for a, b in zip(compact[:16], compact[16:], strict=True)], (41, 59, 56, 54) * 2,
            f"Original fold-1 PrefixSpan vocabulary. The four patterns below 5% support were {', '.join(discarded)}.")
    start = len(p.story)
    p.section("Appendix B. Neural and Matched-Input Comparisons")
    p.add("Conv1D uses two length-preserving 16-filter layers on the ten ratings (one-hot) and time gaps, alongside "
          "the six base features. MLP and tree controls receive corresponding history information in tabular form. "
          "PyTorch 2.7.1 CPU, a fold-local development subset and reloadable checkpoints were used "
          "(PyTorch developers, 2026). This comparison belongs to the original-history sensitivity analysis.")
    p.table(("Configuration", "AP", "AP SD", "Recall"),
            [(display(row["model"]), fmt(row["ap_risk_mean"], 4), fmt(row["ap_risk_std"], 4),
              percent(row["recall_risk_mean"])) for row in rows(run / "neural_comparison/summary.csv")],
            (180, 72, 72, 86), "Original matched-history and PrefixSpan neural results on ten folds.")
    p.story[start:] = [KeepTogether(p.story[start:])]
    p.build(output, title)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "report.pdf")
    args = parser.parse_args()
    report(args.code, args.output)
