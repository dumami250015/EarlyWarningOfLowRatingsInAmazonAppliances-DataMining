"""Create the template-aligned report from validated experiment artifacts."""
import argparse
import csv
import json
import os
import re
from collections import defaultdict
from html import escape
from io import BytesIO
from pathlib import Path
from statistics import mean, stdev

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
INK = colors.HexColor("#171717")
WIDTH = 420
MARGIN = (letter[0] - WIDTH - 12) / 2
MODELS = {
    "j48": "Weka J48", "catboost": "CatBoost", "catboost_prefixspan": "CatBoost + PrefixSpan",
    "xgboost": "XGBoost", "xgboost_prefixspan": "XGBoost + PrefixSpan",
}
MEMBERS = (("Võ Trí Khôi", "ITCSIU24045"), ("Trương Minh Trí", "ITCSIU24090"), ("Đồng Đức Dũng", "ITCSIU24023"))
CITATIONS = {
    "1": "Hou et al., 2024", "2": "University of Waikato, n.d.",
    "3, 4": "Prokhorenkova et al., 2018; Chen &amp; Guestrin, 2016",
    "5": "Pei et al., 2004", "2, 6": "University of Waikato, n.d.; Reutemann, n.d.",
    "7": "scikit-learn developers, n.d.", "8": "PyTorch developers, n.d.",
}


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value, n=3):
    return f"{float(value):,.{n}f}"


def percent(value, n=2):
    return f"{float(value):.{n}%}"


def setup_fonts():
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    regular, bold = fonts / "times.ttf", fonts / "timesbd.ttf"
    if not regular.is_file() or not bold.is_file():
        import matplotlib

        fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        regular, bold = fonts / "DejaVuSerif.ttf", fonts / "DejaVuSerif-Bold.ttf"
    pdfmetrics.registerFont(TTFont("ReportText", str(regular)))
    pdfmetrics.registerFont(TTFont("ReportBold", str(bold)))
    pdfmetrics.registerFontFamily("ReportText", normal="ReportText", bold="ReportBold")
    base = ParagraphStyle("base", fontName="ReportText", textColor=INK, fontSize=10.5, leading=13,
                          spaceAfter=6, alignment=TA_JUSTIFY)

    def style(name, **options):
        return ParagraphStyle(name, parent=base, **options)

    return dict(
        cover=style("cover", fontName="ReportBold", fontSize=23, leading=25, spaceAfter=16, alignment=TA_LEFT),
        title=style("title", fontName="ReportBold", fontSize=13, leading=16, spaceBefore=12, spaceAfter=6,
                    alignment=TA_LEFT, keepWithNext=True),
        sub=style("sub", fontName="ReportBold", fontSize=10.5, leading=13, spaceBefore=7, spaceAfter=4,
                  alignment=TA_LEFT, keepWithNext=True),
        body=base,
        abstract_head=style("abstract head", fontName="ReportBold", alignment=TA_CENTER,
                            spaceBefore=14, keepWithNext=True),
        abstract=style("abstract", leftIndent=30, rightIndent=30, spaceAfter=13),
        author=style("author", alignment=TA_LEFT, spaceAfter=0),
        note=style("note", fontSize=9, leading=11),
        code=style("code", fontName="Courier", fontSize=8, leading=10.5, alignment=TA_LEFT),
        cell=style("cell", fontSize=9, leading=11, spaceAfter=0, alignment=TA_LEFT),
        header=style("header", fontName="ReportBold", fontSize=9, leading=11, spaceAfter=0, alignment=TA_LEFT),
        table_caption=style("table caption", fontSize=9.5, leading=11.5, spaceBefore=4, spaceAfter=5,
                            alignment=TA_LEFT, keepWithNext=True),
        chart=style("chart", fontSize=9.5, leading=11.5, spaceBefore=3, alignment=TA_LEFT),
        reference=style("reference", leftIndent=12, firstLineIndent=-12, alignment=TA_LEFT),
    )


def small_caps(value, size):
    return "".join(f'<font size="{size}">{escape(part.upper())}</font>' if part.islower() else escape(part)
                   for part in re.split(r"([a-z]+)", value))


def cohort_plot(profile):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    counts = profile["reviews_per_product_bins"]
    bins = ("1–4", "5–9", "10–14", "15–29", "30+")
    with plt.rc_context({"font.family": "serif", "font.size": 8, "axes.titlesize": 9}):
        fig, (history, outcome) = plt.subplots(1, 2, figsize=(WIDTH / 72, 1.55), layout="constrained")
        panels = (
            (history, "(a) Reviews per parent product", bins, [counts[key] for key in bins], ["#294862"] * len(bins)),
            (outcome, "(b) Class balance", ("NORMAL", "RISK"),
             [profile["normal_count"], profile["risk_count"]], ["#294862", "#777777"]),
        )
        for ax, title, labels, values, palette in panels:
            bars = ax.bar(labels, values, color=palette, width=.63)
            ax.bar_label(bars, labels=[f"{value:,}" for value in values], padding=2, fontsize=7)
            ax.set_title(title, loc="left")
            ax.set_ylim(0, 1.21 * max(values))
            ax.set_ylabel("Parent products")
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.spines[["right", "top"]].set_visible(False)
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=300)
        plt.close(fig)
    buffer.seek(0)
    return buffer


def score_plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 10})

    fig, ax = plt.subplots(figsize=(7.2, 2.45), layout="constrained")
    order = list(MODELS)
    xpos = [float(summary[name]["ap_risk_mean"]) for name in order]
    error = [float(summary[name]["ap_risk_std"]) for name in order]
    ax.errorbar(xpos, range(5), xerr=error, fmt="o", color="#294862", capsize=4)
    prevalence = float(summary["j48"]["risk_prevalence_mean"])
    ax.axvline(prevalence, linestyle="--", color="#545454", linewidth=1)
    ax.set_yticks(range(5), [MODELS[name] for name in order])
    ax.invert_yaxis()
    ax.set_xlabel("Average Precision for RISK")
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def build(output, prepared, run, models, tuned=None, temporal=None, neural=None):
    profile = read_json(prepared / "data_profile.json")
    run_info = read_json(run / "run_info.json")
    model_info = read_json(models / "model_metadata.json")
    summary = {row["model"]: row for row in rows(run / "summary.csv")}
    if run_info["mode"] != "cv" or not run_info["complete_cv"] or set(summary) != set(MODELS):
        raise ValueError("The report requires the complete real-data, five-model CV")
    if not profile.get("source_url") or model_info["products_sha256"] != run_info["products_sha256"] or profile["products_sha256"] != run_info["products_sha256"]:
        raise ValueError("Profile, CV and model data do not agree")
    stages = rows(run / "stage_times_by_fold.csv")
    metrics = rows(run / "metrics_by_fold.csv")
    sds = defaultdict(list)
    for row in rows(run / "paired_deltas.csv"):
        if row["metric"] == "ap_risk":
            sds[(row["candidate_model"], row["reference_model"])].append(float(row["delta"]))
    best = max(summary, key=lambda model: float(summary[model]["ap_risk_mean"]))
    j48 = summary["j48"]
    size = profile["products_used"]
    prevalence = profile["risk_count"] / size
    styles = setup_fonts()
    story = []
    table_number = 0

    def paragraph(value, style="body"):
        for key, citation in CITATIONS.items():
            value = value.replace(f" [{key}]", f" ({citation})")
        story.append(Paragraph(value, styles[style]))

    def heading(value):
        paragraph(small_caps(value, 10), "title")

    def sub(value):
        paragraph(value, "sub")

    def table(header, entries, widths, caption):
        nonlocal table_number
        table_number += 1
        paragraph(f"<b>Table {table_number}.</b> {escape(caption)}", "table_caption")
        values = [[Paragraph(escape(str(cell)), styles["header"]) for cell in header]]
        values.extend([Paragraph(escape(str(cell)), styles["cell"]) for cell in row] for row in entries)
        item = Table(values, colWidths=[width * WIDTH / sum(widths) for width in widths],
                     repeatRows=1, hAlign="LEFT")
        item.setStyle(TableStyle([
            ("LINEABOVE", (0, 0), (-1, 0), .8, INK),
            ("LINEBELOW", (0, 0), (-1, 0), .4, INK),
            ("LINEBELOW", (0, -1), (-1, -1), .7, INK),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(item)
        story.append(Spacer(1, 6))

    def figure(item, number, caption):
        story.append(KeepTogether([item, Paragraph(f"<b>Figure {number}.</b> {caption}", styles["chart"])]))

    def pair(a, b):
        return mean(sds[(a, b)])

    def confusion(name):
        current = summary[name]
        return [int(current[f"{field}_total"]) for field in ("tn", "fp", "fn", "tp")]

    title = "Early Warning of Low Ratings in Amazon Appliances"
    paragraph(small_caps(title, 18), "cover")
    authors = [Paragraph(f"<b>{escape(name)}</b><br/>{student_id}", styles["author"])
               for name, student_id in MEMBERS]
    story.append(Table([authors], colWidths=[WIDTH / len(authors)] * len(authors), hAlign="LEFT",
                       style=[("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    paragraph("ABSTRACT", "abstract_head")
    paragraph(f"We predict whether at least two of an Amazon Appliances product’s next five reviews will receive one or two stars, "
              f"using only its first ten reviews. The cohort includes {size:,} parent products and {profile['risk_count']:,} "
              f"positive outcomes ({percent(prevalence)}). In product-level stratified 10-fold cross-validation, Weka J48 reaches "
              f"{fmt(j48['ap_risk_mean'], 4)} mean average precision (AP), CatBoost reaches "
              f"{fmt(summary['catboost']['ap_risk_mean'], 4)}, and {MODELS[best]} reaches "
              f"{fmt(summary[best]['ap_risk_mean'], 4)}, the highest AP in the fixed comparison. The fold-local PrefixSpan features "
              "yield small AP gains in both boosting families. We also quantify how these features change missed cases and false alerts "
              "at a fixed decision threshold.", "abstract")
    heading("1. Introduction")
    paragraph("This study builds a reproducible data mining framework that combines binary classification and sequential pattern mining. The unit of analysis is an Amazon parent product, which can group multiple variants. The prediction is made at the tenth valid observed review. The target is whether at least two of reviews 11–15 have a one- or two-star rating.")
    paragraph("The study asks whether tree boosting improves on a single decision tree, and whether adding ordered historical patterns improves the same boosting model. Weka J48 is the baseline. CatBoost is the second classifier and XGBoost is an independent boosting comparison. PrefixSpan is implemented for a three-symbol historical alphabet and evaluated by adding its features to both boosting families.")
    paragraph("<b>Evaluation scope.</b> We use the Appliances category of Amazon Reviews’23 (Hou et al., 2024). "
              "The evaluation holds the product partitions fixed across models and examines both ranking quality and the operational "
              "costs of false alerts and missed cases.")
    sub("Study questions")
    table(("Question", "Comparison"), [
        ("Does the learning algorithm improve ranking on the six historical features?", "CatBoost and XGBoost compared with the Weka baseline on the same folds."),
        ("Do repeated historical sequences provide incremental signal?", "Compare each boosting model with and without train-only PrefixSpan columns."),
    ], [237, 254], "Research questions and corresponding comparisons.")

    heading("2. Data Pre-Processing")
    sub("2.1 Raw Data Overview")
    dates = profile["clean_timestamp_range_utc"]
    paragraph(f"The pinned file contains {profile['raw_rows']:,} newline-delimited review records with ten review fields. "
              f"Valid reviews span {dates[0][:10]} through {dates[1][:10]} in UTC. The relational staging table keeps five fields. "
              "Title, text, images, helpful votes and verified purchase are excluded from the predictors. The exact source revision and SHA-256 "
              "are available in the data manifest. [1]")
    table(("Raw attribute", "Type", "Role"), [
        ("parent_asin", "String", "Parent-product grouping key; one eligible group becomes one sample."),
        ("asin", "String", "Variant identifier used in the event deduplication key."),
        ("user_id", "String", "Reviewer identifier used solely for event deduplication."),
        (profile["source_config"]["timestamp_field"], "Integer", "Review time in UTC milliseconds; determines order."),
        ("rating", "Numeric", "Integer-equivalent star value in 1–5; input history and future label."),
    ], [108, 82, 301], "Review fields retained in the staging table.")
    sub("2.2 Data Cleaning Process")
    paragraph("The Python reader streams UTF-8 JSON and assigns each rejected row a single reason. It validates three nonblank IDs, valid star values, and integer timestamps in the configured source period. SQLite deduplicates the compound review key. Records with low ratings or large time gaps remain if valid. Groups with fewer than 15 clean reviews or ambiguous order within the first 15 or across reviews 15 and 16 are excluded.")
    table(("Review-level accounting", "Count", "Product-level accounting", "Count"), [
        ("Raw reviews", f"{profile['raw_rows']:,}", "Parent products with clean reviews", f"{profile['products_total']:,}"),
        ("Bad JSON / missing IDs", f"{profile['invalid_json']:,} / {profile['missing_id']:,}", "Fewer than 15 clean reviews", f"{profile['products_under_15']:,}"),
        ("Bad rating / timestamp", f"{profile['invalid_rating']:,} / {profile['invalid_timestamp']:,}", "Ambiguous review order", f"{profile['products_tied_timestamp']:,}"),
        ("Duplicate review keys", f"{profile['duplicates_removed']:,}", "Eligible products", f"{size:,}"),
        ("Clean reviews", f"{profile['clean_reviews']:,}", "NORMAL / RISK", f"{profile['normal_count']:,} / {profile['risk_count']:,}"),
    ], [144, 81, 176, 90], "Review cleaning and construction of the eligible product cohort.")
    figure(Image(cohort_plot(profile), width=WIDTH, height=1.55 * 72), 1,
           "Clean review counts before eligibility filtering (a) and class balance in the eligible cohort (b).")
    paragraph(f"The cohort additionally contains {profile['products_between_10_and_14']:,} parent products with 10–14 reviews before cohort filtering. Their ten-review history could support inference, while their complete five-review outcome had yet to be observed in this snapshot.", "note")

    sub("2.3 Data Transformation")
    p50 = profile["span_days_percentiles"]["p50"]
    p90 = profile["span_days_percentiles"]["p90"]
    paragraph(f"The labeled output is a five-column product table with ID, ten scores, ten timestamps, future low-count and class. Only the history enters feature construction. The six base predictors are listed below. The time span has a median of {fmt(p50, 1)} days and a 90th percentile of {fmt(p90, 1)} days. It is expressed in days, calculated from integer-millisecond differences.")
    table(("Base feature", "Computation from reviews 1–10"), [
        ("mean_rating", "Arithmetic mean of ten observed star scores."),
        ("low_ratio", "Number of ratings 1–2 divided by ten."),
        ("neutral_ratio", "Number of three-star ratings divided by ten."),
        ("high_ratio", "Number of ratings 4–5 divided by ten."),
        ("last_rating", "Rating at review 10."),
        ("span_days", "Elapsed days from review 1 to review 10."),
    ], [134, 357], "Base predictors available after the tenth review.")
    paragraph("Example. A history of 5, 5, 4, 5, 3, 5, 4, 2, 5, 1 gives a mean of 3.9, a low-rating fraction of 0.2, and a most recent rating of 1. A later sequence of 4, 2, 5, 1, 4 gives two low ratings and label RISK. Those future values change the target only.")
    heading("3. Classification/Prediction Algorithm")
    sub("3.1 Model Selection")
    paragraph("J48 is Weka’s C4.5 decision tree implementation. A single tree is interpretable enough for a baseline and supports numeric attributes and class probability distributions. The Weka defaults are held fixed across folds. [2]")
    sub("3.2 Implementation Process")
    paragraph("Python serializes the six numeric columns and nominal class {NORMAL,RISK} to ARFF. The project uses python-weka-wrapper3 and JPype to invoke J48 in a JVM. Tests validate the exact column schema and compatible headers, preserve the held-out label outside the prediction instance, and compare scores before and after serialization. The wrapper signals compatible headers with a null result, which was a specific integration check. [2, 6]")
    sub("3.3 Results")
    table(("Accuracy", "RISK precision", "RISK recall", "Mean fit", "Mean test prediction"), [
        (percent(j48["accuracy_mean"]), percent(j48["precision_risk_mean"]), percent(j48["recall_risk_mean"]),
         f"{fmt(j48['fit_ms_mean'], 1)} ms", f"{fmt(j48['predict_ms_mean'], 1)} ms"),
    ], [92, 100, 94, 85, 120], "Mean Weka J48 performance and runtime over the ten outer folds.")

    heading("4. Improvement of Results")
    sub("4.1 Methodology")
    paragraph("CatBoost and XGBoost iteratively fit tree ensembles using binary log loss. The fixed comparison uses 300 iterations or trees, depth 4, learning rate 0.05, CPU execution and two requested threads. XGBoost uses histogram split finding. Each family uses identical settings with and without sequence features, which isolates the effect of adding those features within that family. [3, 4]")
    paragraph("PrefixSpan maps 1–2 stars to L, 3 to M and 4–5 to H. In each outer training part it projects sequence suffixes and extends a prefix with each candidate symbol. Support is the fraction of distinct products that contain the ordered subsequence, with gaps allowed. It keeps lengths two and three at or above 5% training support. An ordered binary feature vector records presence for each retained pattern. The same training vocabulary transforms the associated test fold and serves both boosting families. [5]")
    pattern_counts = [int(row["n_patterns"]) for row in metrics if row["model"] == "catboost_prefixspan"]
    count_text = str(pattern_counts[0]) if min(pattern_counts) == max(pattern_counts) else f"{min(pattern_counts)} to {max(pattern_counts)}"
    paragraph(f"Per-fold vocabularies contained {count_text} patterns. The example history in Section 2 contains H–L–L, using review positions 7, 8 and 10. The future window does not enter the symbol sequence.")
    sub("4.2 Comparison of Results")
    comparison_rows = []
    for (candidate, reference), scores in sds.items():
        comparison_rows.append((MODELS[candidate], MODELS[reference], f"{mean(scores):+.4f}", f"{stdev(scores):.4f}",
                                f"{sum(score > 0 for score in scores)}/{len(scores)}"))
    table(("Candidate", "Reference", "Mean Δ AP", "SD of Δ", "Higher AP"), comparison_rows, [133, 130, 79, 74, 75],
          "Paired AP differences on the same test folds. Higher AP gives the number of folds favoring the candidate.")
    paragraph(f"CatBoost changes mean AP by {pair('catboost', 'j48'):+.4f} relative to J48. Adding PrefixSpan changes mean AP by {pair('catboost_prefixspan', 'catboost'):+.4f} in CatBoost and by {pair('xgboost_prefixspan', 'xgboost'):+.4f} in XGBoost. Both sequence gains are small compared with the variation of matched differences. The evidence for improvement is clearer for switching the classifier than for adding these patterns.", "body")
    if tuned:
        tuning = {row["model"]: row for row in rows(tuned / "summary.csv")}
        if set(tuning) != set(MODELS):
            raise ValueError("Incomplete tuned comparison")
        tuning_info = read_json(tuned / "run_info.json")
        if tuning_info["folds_sha256"] != run_info["folds_sha256"] or tuning_info["products_sha256"] != run_info["products_sha256"]:
            raise ValueError("Tuned and fixed results do not share the same folds and source")
        n_fits = len(rows(tuned / "inner_search.csv"))
        chosen = read_json(tuned / "selected_params_by_fold.json")
        search_seconds = sum(fold["search_ms"] for fold in chosen.values()) / 1000
        paragraph(f"In a separate nested sensitivity analysis, nine configurations per boosting family were scored on three inner folds using base predictors. The chosen parameters were shared between the base and sequence variants of each family. The search used {n_fits} inner fits and {fmt(search_seconds, 1)} seconds across ten outer folds. This comparison uses the same held-out products as the fixed run.")
        table(("Model", "Fixed AP", "Nested-search AP"), [(MODELS[name], fmt(summary[name]["ap_risk_mean"], 4), fmt(tuning[name]["ap_risk_mean"], 4)) for name in MODELS],
              [229, 112, 150], "Mean AP with fixed parameters and nested hyperparameter selection.")
        tuned_best = max(tuning, key=lambda name: float(tuning[name]["ap_risk_mean"]))
        paragraph(f"{MODELS[tuned_best]} has the highest nested-search AP ({fmt(tuning[tuned_best]['ap_risk_mean'], 4)}), "
                  f"{float(tuning[tuned_best]['ap_risk_mean']) - float(summary[best]['ap_risk_mean']):+.4f} versus the best fixed AP.", "note")

    heading("5. Model Evaluation")
    sub("5.1 Performance Metrics")
    paragraph(f"We used stratified 10-fold cross-validation on parent-product IDs, with seed 42 and a common held-out partition for every model. Each eligible product contributed exactly one test prediction per model. AP is computed from unthresholded RISK scores and averaged over folds. Accuracy, Macro-F1 and class metrics use p ≥ 0.5. The tied-score AP reference is {percent(prevalence)}. Always predicting NORMAL would give {percent(1 - prevalence)} accuracy and zero RISK recall. [7]")
    table(("Model", "AP mean ± SD", "Accuracy", "Macro-F1", "Precision", "Recall"),
          [(MODELS[name], f"{fmt(item['ap_risk_mean'],4)} ± {fmt(item['ap_risk_std'],4)}",
            percent(item["accuracy_mean"], 1), fmt(item["macro_f1_mean"]),
            percent(item["precision_risk_mean"], 1), percent(item["recall_risk_mean"], 1))
           for name, item in summary.items()], [141, 101, 69, 63, 61, 56],
          "Fixed-configuration performance. Precision and recall refer to the RISK class.")
    table(("Model", "TN", "FP", "FN", "TP", "Fit ms", "Batch ms / product"),
          [(MODELS[name], *[f"{value:,}" for value in confusion(name)], fmt(item["fit_ms_mean"], 1),
            fmt(item["predict_ms_per_product_mean"], 4)) for name, item in summary.items()],
          [142, 50, 45, 50, 45, 58, 101], "Pooled held-out confusion counts and mean fold runtime at the 0.5 threshold.")
    paragraph("Weka scores instances individually while the boosting libraries predict in batches. Batch cost per product is a throughput measure.", "note")
    paragraph(f"Shared operations per fold averaged {fmt(mean(float(row['arff_write_ms']) for row in stages),1)} ms to write ARFF, "
              f"{fmt(mean(float(row['arff_load_ms']) for row in stages),1)} ms to load and validate ARFF, "
              f"{fmt(mean(float(row['mine_ms']) for row in stages),1)} ms for mining and "
              f"{fmt(mean(float(row['transform_test_ms']) for row in stages),1)} ms for the test sequence transform. "
              f"The sequence transform plus prediction averaged {fmt(summary['catboost_prefixspan']['sequence_plus_predict_ms_per_product_mean'],4)} and "
              f"{fmt(summary['xgboost_prefixspan']['sequence_plus_predict_ms_per_product_mean'],4)} ms/product for CatBoost and XGBoost respectively.")
    with BytesIO() as plot:
        score_plot(summary, plot)
        plot.seek(0)
        figure(Image(plot, width=WIDTH, height=WIDTH * 2.45 / 7.2), 2,
               "Mean AP across folds with one sample standard deviation. The dashed line marks RISK prevalence.")

        sub("5.2 Analysis of Results")
        _, best_fp, best_fn, best_tp = confusion(best)
        _, j48_fp, j48_fn, _ = confusion("j48")
        paragraph(f"The highest-AP configuration, {MODELS[best]}, produces {best_tp:,} true alerts, {best_fp:,} false alarms and {best_fn:,} missed risk cases at 0.5. J48 has {j48_fp:,} false alarms and {j48_fn:,} misses at the same cutoff. These counts describe alert behavior at one threshold, while AP measures ordering over thresholds. An operating threshold can be revisited using only development data and a specified cost for missed and false alerts.")
        for family in ("catboost", "xgboost"):
            _, fp_base, fn_base, _ = confusion(family)
            _, fp_seq, fn_seq, _ = confusion(family + "_prefixspan")
            paragraph(f"Within {MODELS[family]}, adding patterns changes false alarms by {fp_seq - fp_base:+,} "
                      f"and missed positives by {fn_seq - fn_base:+,} at 0.5. These differences help identify "
                      "what changes in the operational error profile.")
        product_by_id = {}
        from data_io import read_products
        for sample in read_products(prepared / "products.csv.gz"):
            product_by_id[sample.parent_asin] = sample
        selected = [row for row in rows(run / "predictions.csv") if row["model"] == best]
        errors = []
        for name, true_score, predicted in (("False positive", "0", "1"), ("False negative", "1", "0")):
            candidates = [row for row in selected if row["y_true"] == true_score and row["y_pred"] == predicted]
            if candidates:
                example = max(candidates, key=lambda row: abs(float(row["p_risk"]) - .5))
                sample = product_by_id[example["parent_asin"]]
                low = sum(rating <= 2 for rating in sample.history.ratings)
                errors.append((name, sample.parent_asin, ", ".join(map(str, sample.history.ratings)) + f" ({low} low)",
                               fmt(example["p_risk"], 4), str(sample.future_low_count)))
        if errors:
            table(("Error type", "Parent ID", "Historical ratings", "p(RISK)", "Future low"), errors,
                  [95, 105, 165, 61, 65], "Illustrative held-out errors from the highest-AP fixed configuration.")
            paragraph("The cases are chosen by distance from the decision threshold within each error type. They illustrate errors, and their selection gives no estimate of their frequency or causes. The decision-time histories and later outcomes are kept separate.", "note")
        paragraph("Eligibility favors products that obtained enough reviews before the end of observation. The 10-fold partition tests generalization to held-out parent IDs from the same corpus. It allows calendar periods to overlap across folds, and the models predict review-rating outcomes rather than product defects. Score calibration, alternative horizons, and review volumes outside Appliances remain separate questions.")
        if temporal:
            temporal_info = read_json(temporal / "temporal_info.json")
            time_results = {row["model"]: row for row in rows(temporal / "summary.csv")}
            paragraph(f"A separate calendar holdout uses {escape(temporal_info['cutoff_utc'])}. There are {temporal_info['train_products']:,} train products with known outcomes by the cutoff, {temporal_info['test_products']:,} later test products and {temporal_info['crossing_products']:,} exclusions that straddle it. Calendar test prevalence is {percent(time_results['j48']['risk_prevalence_mean'])}, so raw AP across these two cohorts requires different reference levels.")
            table(("Model", "Calendar AP", "Calendar recall"), [(MODELS[name], fmt(time_results[name]["ap_risk_mean"], 4),
                  percent(time_results[name]["recall_risk_mean"])) for name in MODELS], [249, 121, 121],
                  "Performance on the separate calendar holdout.")
        heading("6. Conclusions")
        next_step = ("repeat the calendar assessment at additional prespecified dates" if temporal
                     else "assess performance on an independently chosen calendar holdout")
        catboost_deltas = sds[("catboost", "j48")]
        paragraph(f"CatBoost increased mean AP from {fmt(j48['ap_risk_mean'], 4)} with Weka J48 to "
                  f"{fmt(summary['catboost']['ap_risk_mean'], 4)} on the same six predictors and led on "
                  f"{sum(delta > 0 for delta in catboost_deltas)} of {len(catboost_deltas)} test folds. "
                  f"{MODELS[best]} reached {fmt(summary[best]['ap_risk_mean'], 4)}, the highest mean AP in the fixed comparison. "
                  "The incremental changes from PrefixSpan were small relative to fold-to-fold variation. "
                  f"Future work can {next_step} and study calibration before extrapolating to other Amazon categories.")

        heading("7. References")
        references = (
            ("Hou, Y., et al. (2024). Bridging Language and Items for Retrieval and Recommendation. Amazon Reviews’23.",
             "https://arxiv.org/abs/2403.03952"),
            ("University of Waikato. (n.d.). Weka J48 and ARFF documentation.",
             "https://weka.sourceforge.io/doc.dev/weka/classifiers/trees/J48.html"),
            ("Prokhorenkova, L., et al. (2018). CatBoost: Unbiased boosting with categorical features. NeurIPS.",
             "https://arxiv.org/abs/1706.09516"),
            ("Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. KDD.",
             "https://doi.org/10.1145/2939672.2939785"),
            ("Pei, J., et al. (2004). Mining sequential patterns by pattern-growth: The PrefixSpan approach. IEEE TKDE, 16(11).",
             "https://doi.org/10.1109/TKDE.2004.77"),
            ("Reutemann, P. (n.d.). python-weka-wrapper3 examples and API documentation.",
             "https://fracpete.github.io/python-weka-wrapper3/examples.html"),
            ("scikit-learn developers. (n.d.). StratifiedKFold and average_precision_score.",
             "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html"),
        )
        if neural:
            references += (("PyTorch developers. (n.d.). Conv1d and BCEWithLogitsLoss.",
                            "https://docs.pytorch.org/docs/2.7/generated/torch.nn.BCEWithLogitsLoss.html"),)
        for citation, link in sorted(references, key=lambda reference: reference[0].lower()):
            paragraph(f"<link href='{link}'>{escape(citation)}</link>", "reference")
        heading("Appendix A. Reproduction")
        environment = run_info["environment"]
        paragraph(f"Recorded environment: Python {escape(environment['python'])}, Java {escape(environment['java'])}, "
                  f"Weka {escape(environment['weka'])}, SQLite {escape(environment['sqlite'])}. "
                  "Run setup, evaluation and inference from code/ using README.md and the pinned requirements. "
                  "The prepared data manifest lists the raw source, revision, byte count and SHA-256. "
                  "Use folds.csv to reproduce the product partitions.")
        paragraph("<b>Primary result artifacts.</b> predictions.csv contains the held-out scores. "
                  "metrics_by_fold.csv, summary.csv and paired_deltas.csv contain the analysis tables. "
                  "stage_times_by_fold.csv records shared processing durations. run_info.json stores their provenance.")
        if neural:
            supplemental = read_json(neural / "run_info.json")
            if (not supplemental["complete_cv"] or supplemental["products_sha256"] != run_info["products_sha256"]
                    or supplemental["folds_sha256"] != run_info["folds_sha256"]):
                raise ValueError("Neural comparison requires the same complete product partition")
            extra = {row["model"]: row for row in rows(neural / "summary.csv")}
            labels = {"mlp": "MLP (base)", "mlp_prefixspan": "MLP + PrefixSpan",
                      "mlp_history": "MLP (matched history)", "cnn1d_history": "Conv1D (matched history)",
                      "catboost_history": "CatBoost (matched history)", "xgboost_history": "XGBoost (matched history)"}
            heading("Appendix B. Neural and Matched-Input Comparisons")
            paragraph("We tested two-layer MLPs on six base columns and on the same columns plus PrefixSpan flags. A separate Conv1D uses the six base predictors, one-hot star levels at ten positions and one log1p gap channel. Its counterpart MLP and tree controls receive the same information in tabular form: base predictors, ten star levels and nine log1p day gaps. Conv1D uses two length-preserving 16-filter layers and preserves event positions before the final head. [8]")
            paragraph(f"PyTorch {escape(supplemental['torch'])} ran on CPU. We minimized binary cross-entropy on logits and selected the epoch by AP on a stratified 15% subset of each outer train fold, with a {supplemental['max_epochs']}-epoch cap and patience four. The scaler and any sequence dictionary were learned independently inside that split, then refitted on all outer training rows before test scoring. Checkpoint files preserve the fitted scaler and state.")
            table(("Configuration", "AP mean ± SD", "Macro-F1", "RISK recall"),
                  [(labels[name], f"{fmt(item['ap_risk_mean'],4)} ± {fmt(item['ap_risk_std'],4)}",
                    fmt(item["macro_f1_mean"]), percent(item["recall_risk_mean"])) for name, item in extra.items()],
                  [197, 115, 87, 92], "Supplementary neural and matched-input comparisons on the original ten folds.")
            cnn = float(extra["cnn1d_history"]["ap_risk_mean"])
            mlp = float(extra["mlp_history"]["ap_risk_mean"])
            tree = max(("catboost_history", "xgboost_history"), key=lambda name: float(extra[name]["ap_risk_mean"]))
            paragraph(f"On matched inputs, Conv1D changes mean AP by {cnn - mlp:+.4f} versus the history MLP and by "
                      f"{cnn - float(extra[tree]['ap_risk_mean']):+.4f} versus {labels[tree]}. "
                      "These are additional descriptive comparisons on the existing folds. The five-model fixed run remains the primary analysis.")
        output.parent.mkdir(parents=True, exist_ok=True)
        doc = SimpleDocTemplate(str(output), pagesize=letter, leftMargin=MARGIN, rightMargin=MARGIN,
                                topMargin=60, bottomMargin=47, title=title,
                                author=", ".join(name for name, _ in MEMBERS))

        def page(canvas, document):
            left = MARGIN + 6
            canvas.setStrokeColor(INK)
            canvas.setLineWidth(.55)
            canvas.line(left, letter[1] - 46, left + WIDTH, letter[1] - 46)
            canvas.setFillColor(INK)
            canvas.setFont("ReportText", 9)
            canvas.drawString(left, letter[1] - 41, "Data Mining Project Report | IT160IU | Fall 2026")
            canvas.drawCentredString(letter[0] / 2, 30, str(document.page))

        doc.build(story, onFirstPage=page, onLaterPages=page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "report.pdf")
    parser.add_argument("--prepared", type=Path, default=ROOT / "data" / "prepared")
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "experiment_01")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--verification", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--tuned", type=Path)
    parser.add_argument("--temporal", type=Path)
    parser.add_argument("--neural", type=Path)
    args = parser.parse_args()
    build(args.output, args.prepared, args.run, args.models, args.tuned, args.temporal, args.neural)
