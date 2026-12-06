"""Build the research report from versioned, replayable project evidence."""
import argparse
import re
from html import escape
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.platypus import Paragraph, Table
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from build_report import MEMBERS, percent, small_caps
from data_io import read_json, read_products
from features import BASE_FEATURE_NAMES, base_features
from prefixspan import contains_pattern, encode_ratings
from revision_experiment import ROOT, paired_intervals, read_rows
from revision_report import Paper, REPOSITORY_URL
from study_report import average, by, confidence, effects, keep, signed
from study_v5 import MODELS, PROMOTION, verify_evidence
from study_v5_checks import SETTINGS, verify_checks
from study_v5_replay import verify_replay
from study_v5_review import verify_review
from study_v5_report_support import verify_report_evidence

TITLE = "Early Warning of Low Ratings in Amazon Appliances"
DISPLAY = {"base": "Base", "context": "Context", "text": "Text", "pruned": "Pruned",
           "lean": "Lean", "mixture": "Base-text mixture"}
REFERENCES = (
    ("Breiman, L. (1996). Bagging predictors. Machine Learning, 24, 123–140.", "https://doi.org/10.1007/BF00058655"),
    ("Breiman, L. (2001). Random forests. Machine Learning, 45, 5–32.", "https://doi.org/10.1023/A:1010933404324"),
    ("Canay, I. A., Romano, J. P., & Shaikh, A. M. (2017). Randomization tests under an approximate symmetry assumption. Econometrica, 85, 1013–1030.", "https://doi.org/10.3982/ECTA13081"),
    ("CatBoost developers. CatBoostClassifier documentation. Accessed December 6, 2026.", "https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier"),
    ("Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. JMLR, 11, 2079–2107.", "https://jmlr.org/papers/v11/cawley10a.html"),
    ("Elkan, C. (2001). The foundations of cost-sensitive learning. IJCAI, 973–977.", "https://ijcai.org/proceedings/2001/133"),
    ("Hall, M., Frank, E., Holmes, G., Pfahringer, B., Reutemann, P., & Witten, I. H. (2009). The WEKA data mining software: An update. SIGKDD Explorations, 11, 10–18.", "https://doi.org/10.1145/1656274.1656278"),
    ("Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). Bridging language and items for retrieval and recommendation. arXiv:2403.03952v1.", "https://arxiv.org/abs/2403.03952v1"),
    ("JPype developers. JPype 1.6.0 documentation. Accessed December 6, 2026.", "https://jpype.readthedocs.io/en/v1.6.0/"),
    ("Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. Annals of Statistics, 17, 1217–1241.", "https://doi.org/10.1214/aos/1176347265"),
    ("Landwehr, N., Hall, M., & Frank, E. (2005). Logistic model trees. Machine Learning, 59, 161–205.", "https://doi.org/10.1007/S10994-005-0466-3"),
    ("McAuley Lab (2023). Amazon Reviews’23. Appliances data, field definitions and downloads. Accessed December 6, 2026.", "https://amazon-reviews-2023.github.io/"),
    ("Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. Machine Learning, 52, 239–281.", "https://doi.org/10.1023/A:1024068626366"),
    ("Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. ICML, 625–632.", "https://doi.org/10.1145/1102351.1102430"),
    ("Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. JMLR, 12, 2825–2830.", "https://jmlr.org/papers/v12/pedregosa11a.html"),
    ("Pei, J., Han, J., Mortazavi-Asl, B., Pinto, H., Chen, Q., Dayal, U., & Hsu, M.-C. (2001). PrefixSpan: Mining sequential patterns efficiently by prefix-projected pattern growth. IEEE ICDE, 215–224.", "https://doi.org/10.1109/ICDE.2001.914830"),
    ("Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. Advances in Large Margin Classifiers, 61–74.", "https://home.cs.colorado.edu/~mozer/Teaching/syllabi/6622/papers/Platt1999.pdf"),
    ("Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. NeurIPS, 31.", "https://arxiv.org/abs/1706.09516"),
    ("Quinlan, J. R. (1993). C4.5: Programs for Machine Learning. Morgan Kaufmann. ISBN 9781558602380.", "https://shop.elsevier.com/books/c45/quinlan/978-0-08-050058-4"),
    ("Reutemann, P. Python Weka Wrapper 3 documentation. Accessed December 6, 2026.", "https://fracpete.github.io/python-weka-wrapper3/"),
    ("Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLOS ONE, 10, e0118432.", "https://doi.org/10.1371/journal.pone.0118432"),
    ("Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. International Journal of Forecasting, 16, 437–450.", "https://doi.org/10.1016/S0169-2070(00)00065-0"),
    ("University of Waikato. Weka API: Bagging. Accessed December 6, 2026.", "https://weka.sourceforge.io/doc.dev/weka/classifiers/meta/Bagging.html"),
    ("University of Waikato. Weka API: J48. Accessed December 6, 2026.", "https://weka.sourceforge.io/doc.dev/weka/classifiers/trees/J48.html"),
    ("University of Waikato. Weka API: SimpleLogistic. Accessed December 6, 2026.", "https://weka.sourceforge.io/doc.dev/weka/classifiers/functions/SimpleLogistic.html"),
    ("University of Waikato. Weka Wiki: Use WEKA in your Java code. Accessed December 6, 2026.", "https://waikato.github.io/weka-wiki/use_weka_in_your_java_code/"),
    ("Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained Transformers. NeurIPS, 33.", "https://proceedings.neurips.cc/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html"),
    ("WEKA API Tutorial: How to use WEKA in JAVA. Course assignment playlist. Accessed December 6, 2026.", "https://www.youtube.com/playlist?list=PLea0WJq13cnBVfsPVNyRAus2NK-KhCuzJ"),
    ("Weinberger, K., Dasgupta, A., Langford, J., Smola, A., & Attenberg, J. (2009). Feature hashing for large scale multitask learning. ICML, 1113–1120.", "https://doi.org/10.1145/1553374.1553516"),
    ("Wolpert, D. H. (1992). Stacked generalization. Neural Networks, 5, 241–259.", "https://doi.org/10.1016/S0893-6080(05)80023-1"),
)

class StudyPaper(Paper):
    width = 454

    def table(self, *args, **kwargs):
        super().table(*args, **kwargs)
        self.story[-1].setStyle([("LEFTPADDING", (0, 0), (-1, -1), 3),
                                 ("RIGHTPADDING", (0, 0), (-1, -1), 3)])


def row(rows, **query):
    out = by(rows, **query)
    if len(out) != 1:
        raise ValueError(f"Expected one result for {query}, found {len(out)}")
    return out[0]


def interval(record):
    return f"{signed(record['delta'])} [{signed(record['low'])}, {signed(record['high'])}]"


def cohort_figures(folder, bands, capacity, curves, weights):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 180})
    ink, blue, terra, green = "#223044", "#345f9a", "#ad5540", "#2a846f"
    fig, ax = plt.subplots(figsize=(9.2, 2.38))
    ax.set_axis_off()
    blocks = [
        (.005, .30, "1  Build histories", "Clean and order by parent\nReviews 1-10 produce features"),
        (.35, .30, "2  Fit and replay", "Weka, text and PrefixSpan\nCross-validation and replay"),
        (.695, .30, "3  Allocate reviews", "Sigmoid probability ≥ 0.25\nor output a bounded queue"),
    ]
    for x, w, title, lines in blocks:
        ax.add_patch(plt.Rectangle((x, .35), w, .54, ec=blue, fc="#eef3fa", lw=1.2))
        ax.text(x + .024, .72, title, color=ink, weight="bold")
        ax.text(x + .024, .46, lines, color=ink, va="center")
    for x in (.305, .65):
        ax.annotate("", (x + .043, .61), (x, .61), arrowprops={"arrowstyle": "->", "color": blue, "lw": 1.35})
    ax.text(.008, .20, "Outcome: reviews 11-15", color=terra, weight="bold")
    ax.text(.008, .06, "Known after review 15. The temporal protocol waits for this before fitting or calibrating.", color=ink)
    fig.savefig(folder / "workflow.png", bbox_inches="tight", pad_inches=.05)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.2, 1.52))
    ax.barh([0, 0, 0], [3, 1.6, 2.0], left=[0, 3, 4.6], height=.34, color=[blue, green, terra])
    ax.text(1.5, 0, "Fit on matured history", va="center", ha="center", color="white", weight="bold")
    ax.text(3.8, 0, "Calibration", va="center", ha="center", color="white", weight="bold")
    ax.text(5.6, 0, "Test decisions", va="center", ha="center", color="white", weight="bold")
    ax.set(ylim=(-.5, .45), xlim=(0, 6.6), yticks=[], xticks=[3, 4.6, 6.6],
           xticklabels=["Jan 1, origin - 1", "Jan 1, origin", "Next origin"])
    ax.tick_params(axis="x", length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    fig.savefig(folder / "timeline.png", bbox_inches="tight", pad_inches=.09)
    plt.close(fig)

    years = list(range(2016, 2023))
    fig, ax = plt.subplots(figsize=(8.1, 2.55), layout="constrained")
    for key, name, color, shift in (("text", "Text", terra, -.21), ("mixture", "Mixture", blue, -.07),
                                    ("lean", "Lean", "#6552a1", .07), ("context", "Context", green, .21)):
        points = [row(bands, origin=y, measure="ap", candidate=key, reference="base") for y in years]
        values, lo, hi = (np.array([float(r[k]) for r in points]) for k in ("delta", "low", "high"))
        ax.errorbar(np.arange(7) + shift, values, yerr=np.vstack((values-lo, hi-values)),
                    fmt="o", ms=3.5, color=color, label=name, capsize=2)
    ax.axhline(0, color="#8b929a", lw=.8)
    ax.set(ylabel="Paired AP difference vs Base", xticks=range(7), xticklabels=[*years[:-1], "2022+"])
    ax.legend(loc="best", frameon=False, ncols=4)
    fig.savefig(folder / "forward_ap.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.1, 2.35), layout="constrained")
    for number, year in enumerate(years):
        point = row(bands, origin=year, measure="cost", candidate="sigmoid", reference="no_alerts")
        value, lo, hi = (-float(point[k]) for k in ("delta","high","low"))
        ax.errorbar(number, value, yerr=[[value-lo],[hi-value]], color=blue, fmt="o", capsize=3)
    ax.axhline(0, color="#8b929a", lw=.8)
    ax.set(ylabel="3:1 cost saved per parent", xticks=range(7), xticklabels=[*years[:-1], "2022+"])
    fig.savefig(folder / "cost_savings.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(8.4, 3.15), sharey=True, layout="constrained")
    for year, ax in zip(years, axes.flat):
        points = sorted(by(curves, origin=year), key=lambda r: float(r["weight"]))
        x, y = (np.array([float(r[k]) for r in points]) for k in ("weight", "test_ap"))
        chosen = float(row(weights, origin=year, selected=True)["weight"])
        index = int(np.flatnonzero(x == chosen)[0])
        ax.axhline(0, color="#8b929a", lw=.65)
        ax.plot(x, y-y[0], marker="o", ms=2.8, color=blue)
        ax.scatter(chosen, y[index]-y[0], marker="D", color=terra, s=20, zorder=4)
        ax.set(title=f"{year}{'+' if year == 2022 else ''}", xticks=[0, .5, 1])
    key = axes.flat[-1]
    key.set_axis_off()
    key.scatter(.10, .51, marker="D", color=terra, s=23, transform=key.transAxes)
    key.text(.23, .51, "Weight chosen\non fit OOF", va="center", transform=key.transAxes)
    fig.supxlabel("Weight on text score", fontsize=9)
    fig.supylabel("Held-out AP change vs base", fontsize=9)
    fig.savefig(folder / "weights.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 2.16), layout="constrained")
    y = np.array([float(r["text_minus_base_precision"]) for r in capacity])
    lo, hi = (np.array([float(r[k]) for r in capacity]) for k in ("low", "high"))
    ax.errorbar([int(r["budget_pct"]) for r in capacity], y, yerr=np.vstack((y-lo, hi-y)),
                color=blue, fmt="o-", capsize=3)
    ax.axhline(0, color="#8b929a", lw=.8)
    ax.set(xlabel="Review budget (% of products)", ylabel="Precision difference")
    fig.savefig(folder / "capacity.png")
    plt.close(fig)


def introduction(p, code, profile, old, figures, samples, raw):
    p.section("1. Introduction")
    p.add("An early warning can help a reviewer investigate a product while few customer reports are available. "
          "Data mining extracts useful patterns from large collections of observations. Supervised machine learning uses labeled examples "
          "to score new products. Sequence mining looks for recurring order in the rating history, such as a low rating followed by a high one.")
    p.add("<b>Objective.</b> We built a data mining framework that cleans and orders review histories, classifies products using Weka J48 and "
          "SimpleLogistic over ARFF, mines rating subsequences with PrefixSpan, and tests improvements with ridge Logistic, CatBoost and cross-fitted review text. "
          "Ten-fold cross-validation compared the classifiers. Annual out-of-time evaluations tested later decisions and informed the alert policy.")
    dataset = "https://amazon-reviews-2023.github.io/"
    p.add(f"<b>Dataset Used.</b> The Appliances category of Amazon Reviews’23 contains {profile['raw_rows']:,} review records and "
          f"{profile['products_total']:,} parents with valid reviews (McAuley Lab, 2023 and Hou et al., 2024). "
          f"The pinned revision is <font face='Courier' size='8'>{profile['revision']}</font>. "
          f"The downloaded file contains {profile['raw_bytes']:,} bytes. "
          f'<link href="{dataset}" color="#173e76">{dataset}</link>')
    manifest = read_json(code / "data/prepared/source_manifest.json")
    p.add(f"<b>Raw SHA-256.</b> <font face='Courier' size='8'>{manifest['raw_sha256']}</font>. "
          f'The <link href="{escape(manifest["source_url"], quote=True)}" color="#173e76">pinned archive</link> identifies the exact file. We verified the local snapshot against this digest.')
    p.add("<b>Research questions.</b> RQ1 measured the gain over Weka and tested CatBoost on matched features. RQ2 tested which rating, text and "
          "sequence signals carried across products and time. RQ3 measured the cost and capacity of alerting. Average precision (AP) summarizes RISK "
          "precision across recall levels. Cross-validation estimates performance by scoring each held-out product with a model fitted without that product.")
    p.add("Section 2 defines the cohort. Section 3 evaluates Weka. Section 4 tests improvements, and Section 5 connects discrimination, timing and review capacity. "
          "Section 6 summarizes the deployment decision. The appendices provide commands, attribution and supporting analyses.")
    p.figure(figures / "workflow.png", "From raw histories to Weka, sequence features and a review queue.")

    p.section("2. Data Pre-Processing")
    p.sub("2.1 Raw Data Overview")
    bounds = [value[:10] for value in profile["clean_timestamp_range_utc"]]
    profile_text = read_json(old / "data_profile.json")
    p.add(f"The JSONL snapshot contained {raw['raw_rows']:,} rows and {len(raw['field_occurrences'])} attributes. "
          f"Valid review timestamps ran from {bounds[0]} through {bounds[1]} UTC. Raw star shares for ratings 1 through 5 were "
          + ", ".join(percent(raw["stars"][str(i)]/raw["raw_rows"], 1) for i in range(1, 6)) + ".")
    p.table(("Field", "Type", "Meaning and treatment"), [
        ("rating", "Number", "Stars 1-5. Used in the first-ten predictors and future outcome."),
        ("title", "String", "Short review heading. Included in observed text features."),
        ("text", "String", "Review body. Included in observed text features."),
        ("images", "Array", "Review image metadata. The pipeline scores ratings and text without image inputs."),
        ("asin", "String", "Variant ID. Used for deduplication and variant counts."),
        ("parent_asin", "String", "Product family ID. Used for grouping, joins and splits."),
        ("user_id", "String", "Reviewer ID. Used for deduplication and reviewer diversity."),
        ("timestamp", "Integer", "Unix milliseconds. Used for ordering, gaps and cutoffs."),
        ("helpful_vote", "Integer", "Snapshot vote count. Excluded because it can include votes cast after the decision."),
        ("verified_purchase", "Boolean", "Purchase verification. Encoded as verified/known shares."),
    ], (101, 57, 262), "The ten source attributes and their roles.")
    raw_verified = percent(raw["verification"]["yes"]/raw["raw_rows"],1)
    p.add(f"In the raw corpus {raw_verified} of reviews were verified. Among {profile_text['observed_reviews']:,} first-ten events in the labeled cohort, "
          f"{percent(profile_text['verified_share'],1)} were marked verified. Median title and body lengths were "
          f"{profile_text['median_title_chars']:.0f} and {profile_text['median_body_chars']:.0f} characters. These observed-history statistics have a different denominator from the raw star distribution.")

    p.sub("2.2 Data Cleaning Process")
    blank = raw["missing_and_blank"]
    p.add(f"<b>Missing values.</b> The validity counters were {profile['invalid_json']} invalid JSON rows, {profile['missing_id']} rows with missing IDs, "
          f"{profile['missing_timestamp_field']} with a missing timestamp field and {profile['invalid_rating']} invalid ratings. "
          f"The raw audit counted {blank['title_missing']:,} missing or non-text titles and {blank['title_blank']:,} blank titles, "
          f"with {blank['text_missing']:,} missing or non-text bodies and {blank['text_blank']:,} blank bodies. "
          f"Verification was unknown in {raw['verification']['unknown']:,} records. Optional text defaulted to empty. "
          "Unknown verification contributed zero to both the verified and known indicators.")
    p.add(f"<b>Duplicates.</b> We removed {profile['duplicates_removed']:,} duplicate events "
          f"({percent(profile['duplicates_removed']/profile['raw_rows'],2)} of raw rows). The deduplication key used parent, timestamp, variant, reviewer and rating. "
          "We sorted unique events by timestamp, then excluded products with ambiguous ordering at the first-15 sample boundary.")
    p.table(("Quantity", "Count", "Meaning"), [
        ("Valid reviews", f"{profile['clean_reviews']:,}", "Events after validation and deduplication"),
        ("Parents", f"{profile['products_total']:,}", "Products with a valid review"),
        ("Fewer than 15 reviews", f"{profile['products_under_15']:,}", "Future five-review label unavailable"),
        ("Ambiguous order", f"{profile['products_tied_timestamp']:,}", "Ties within the first 15 or between reviews 15 and 16"),
        ("Labeled parents", f"{profile['products_used']:,}", f"{profile['risk_count']:,} RISK and {profile['normal_count']:,} NORMAL"),
    ], (140, 61, 219), "Cleaning and cohort accounting.")
    spans = np.asarray([base_features(s.history)[-1] for s in samples])
    dates = read_rows(code / "data/prepared/product_dates.csv")
    delays = np.asarray([(int(d["t15_ms"])-int(d["t10_ms"]))/86_400_000 for d in dates])
    p.add(f"<b>Outliers.</b> The 90th percentile of the first-ten history span was {np.quantile(spans,.9):,.0f} days. "
          "We retained long gaps because they reflect slow review arrival and retained one- and two-star reviews as direct evidence of risk.")
    p.figure(old / "eda_extended.png", "Observed history, future label delay and historical rating by class.")
    p.add(f"The history spans overlapped across the two classes. RISK products generally had lower historical mean ratings. "
          f"The median delay from review ten to fifteen was {np.median(delays):,.0f} days, and its 90th percentile was "
          f"{np.quantile(delays,.9):,.0f} days. Equal review counts therefore represent very different calendar horizons.")

    bins = ("0", "1", "2", "3", "4+")
    low_counts = np.array([sum(r <= 2 for r in sample.history.ratings) for sample in samples])
    labels = np.array([sample.label == "RISK" for sample in samples])
    masks = [low_counts == k for k in range(4)] + [low_counts >= 4]
    rates = [float(labels[mask].mean()) for mask in masks]
    fig, ax = plt.subplots(figsize=(7.8, 1.95), layout="constrained")
    ax.bar(bins, np.array(rates)*100, color="#345f9a", width=.51)
    for index, rate in enumerate(rates):
        ax.text(index, rate*100+1.4, percent(rate,1), ha="center", va="bottom", fontsize=8)
    ax.set(xlabel="Low ratings among the first ten reviews", ylabel="RISK (%)", ylim=(0,75))
    fig.savefig(figures / "low_count.png")
    plt.close(fig)
    p.figure(figures / "low_count.png", "Future RISK prevalence rises with historical low-rating count.")
    low_slice = low_counts <= 2
    p.add(f"RISK prevalence rose from {percent(rates[0],1)} with zero historical lows to {percent(rates[-1],1)} with four or more. "
          f"The 0–2 stratum's prevalence was {percent(float(labels[low_slice].mean()),1)}. It contained "
          f"{int(labels[low_slice].sum()):,} RISK products, which matters for the low recall at cutoff 0.5 in Section 5.2.")

    p.sub("2.3 Data Transformation")

    p.add("The timestamp of review ten, t10, fixed the decision. The RISK label was assigned when at least two of reviews 11-15 "
          "had one or two stars. The label became observable at t15. We encoded it as NORMAL/RISK in ARFF and 0/1 in Python. "
          "Verified, unverified and unknown contributed indicator pairs (1,1), (0,1) and (0,0) before averaging across the history.")
    p.add("Logistic regression standardized its inputs using means and standard deviations estimated on training products. "
          "Weka and CatBoost used the original scales in their tree fits. We hashed word and character tokens into fixed-width count vectors and fitted TF-IDF on training data.")
    p.table(("Input family", "Columns", "Definition"), [
        ("Base", 6, "Mean, low/middle/high shares, last rating, history span"),
        ("Context", 28, "Base plus dispersion, recency, gaps, variants, reviewers, verification and length"),
        ("Text", 38, "Context plus five document scores and five review-score summaries"),
        ("Pruned", 15, "Base plus dispersion and recency"),
        ("Lean", 18, "Pruned plus three word scores with stronger regularization"),
    ], (81, 50, 289), "Feature families used in the temporal evaluation.")
    p.add("We retained dispersion and recency in Pruned because they describe the range, timing and concentration of low ratings. "
          "Lean added three summarized text scores to test whether a smaller text block transferred across time. Section 5.4 tests both temporal alternatives against Base.")
    p.sub("Output")
    examples = [next(s for s in samples if s.label == label) for label in ("NORMAL", "RISK")]
    p.table(("Parent", "Ten observed ratings", "Future low ratings", "Class"),
            [(s.parent_asin, " ".join(map(str, s.history.ratings)), s.future_low_count, s.label) for s in examples],
            (94, 161, 88, 77), "Two rows from the cleaned product cohort.")
    p.add("<font face='Courier'>products.csv.gz</font> stores parent IDs, ten ratings and timestamps, the future low-rating count and class. "
          "The product dates file stores t10 and t15 separately. The keyed feature workspaces retain the first-ten text and context. "
          "Section 3.2 shows the ARFF representation of the two rows above.")
    return examples


def weka_section(p, code, wk, j48, weka, examples):
    p.section("3. Classification/Prediction Algorithm")
    p.sub("3.1 Model Selection")
    p.add("We chose Weka J48, the C4.5 implementation, for its small inspectable tree and its fit to the assignment's named decision-tree deliverable "
          "(Quinlan, 1993 and Hall et al., 2009). We used SimpleLogistic as a separate Weka ranker because its LogitBoost terms produce a finer-grained score "
          "(Landwehr et al., 2005). Its AP was the highest among the fixed Weka models in this comparison. Bagged J48 and depth-six RandomForest tested "
          "whether ensembles improved the ranking (Breiman, 1996, 2001).")
    p.add("Three inner folds screened two J48 settings and three Weka Logistic settings. The best inner AP selected the outer-fold Weka comparison. "
          "A separate selection restricted to J48 produced the decision-tree export. This retained an inspectable Step 2 binary and a separate SimpleLogistic ranking binary.")

    p.sub("3.2 Implementation Process")
    p.add("We read the cleaned product file, calculated six numeric base features, then wrote the ordered ARFF header and rows. "
          "The final ARFF attribute declared the nominal values NORMAL followed by RISK. Through JPype and python-weka-wrapper3, "
          f"we started Weka {wk['environment']['weka']} with Java {wk['environment']['java']}, loaded the files as Instances and fitted the classifiers.")
    p.add("We masked the class before calling Weka's probability distribution method and read the RISK class at index 1. "
          "The program saved the classifier and its ARFF header, reloaded both in a fresh process, checked header equality, "
          "and compared probabilities before and after serialization.")
    arff = ("@RELATION appliances\n" + "\n".join(f"@ATTRIBUTE {name} NUMERIC" for name in BASE_FEATURE_NAMES)
           + "\n@ATTRIBUTE class {NORMAL,RISK}\n@DATA\n"
           + "\n".join(",".join([*(f"{v:.4f}" for v in base_features(s.history)), s.label]) for s in examples))
    keep(p, lambda: p.code(arff))
    p.add("<b>Implementation challenges.</b> Attribute order, class encoding and probability indexing had to agree across training and inference. "
          "We separated JVM diagnostics from prediction JSON and verified JDK 17, paths containing spaces, and loading both named Weka binaries. "
          "Fit-only text cross-fitting addressed leakage in the Step 3 comparison.")

    p.sub("3.3 Results")
    models = [("J48 default", j48)] + [(name, by(weka, model=key)) for key, name in (
        ("step2_j48", "J48 export"), ("intermediate_j48", "J48 intermediate"), ("bagging_j48", "Bagged J48"),
        ("rf_depth6", "RandomForest depth 6"), ("simple_logistic", "SimpleLogistic"))]
    p.table(("Weka model", "Accuracy", "RISK P", "RISK R", "RISK F1", "AP", "Fit ms", "Score ms"), [
        (name, *(percent(average(rs, key),1) for key in ("accuracy", "precision_risk", "recall_risk")),
         f"{average(rs,'f1_risk'):.3f}", f"{average(rs,'ap_risk'):.4f}", f"{average(rs,'fit_ms'):.1f}", f"{average(rs,'score_ms'):.1f}")
        for name, rs in models], (117, 64, 52, 52, 61, 52, 62, 72),
        "Ten common folds. P and R denote precision and recall at cutoff 0.5. Score time covers a test fold.")
    rules = wk["tree"]["first_rules"]
    p.code("\n".join(rules))
    leaf_counts = [tuple(map(float, re.search(r"\(([\d.]+)/([\d.]+)\)", line).groups()))
                   for line in rules if ":" in line]
    in_sample = 1 - sum(e for _, e in leaf_counts)/sum(n for n, _ in leaf_counts)
    ties = read_rows(code / "runs/study_v3_weka/selection.csv")
    p.add(f"The exported tree had {wk['tree']['leaves']} leaves and depth {wk['tree']['depth']}. "
          "It classified products with at most two low history ratings as NORMAL. Among products with more low ratings, "
          f"it predicted RISK when mean rating was at most 3.2. The leaf counts imply {percent(in_sample,1)} training accuracy. "
          "For held-out evaluation, the default J48 averaged "
          f"{average(ties,'j48_unique_scores'):.1f} distinct risk scores per fold. Tie-breaking extremes yielded mean AP "
          f"{average(ties,'j48_tie_pessimistic_ap'):.3f} to {average(ties,'j48_tie_optimistic_ap'):.3f}. "
          f"The reported grouped-score AP was {average(ties,'j48_grouped_ap'):.3f}. This range describes possible tie orderings and is separate from sampling uncertainty.")


def fold_rows(rows, key):
    return sorted(by(rows, model=key), key=lambda r: int(r["fold"]))


def sequence_results(code, baseline):
    models = ("catboost_prefixspan", "catboost", "xgboost_prefixspan", "xgboost")
    rows = [{"repeat": 1, "fold": int(r["fold_id"]), "model": r["model"], "ap_risk": float(r["ap_risk"]),
             "n_train": int(r["n_train"]), "n_test": int(r["n_test"])} for r in baseline if r["model"] in models]
    requested = (("catboost_prefixspan", "catboost"), ("xgboost_prefixspan", "xgboost"))
    intervals = paired_intervals(rows, requested)
    rich = effects(read_rows(code / "runs/study_v3/contrasts.csv"), "cat_text_rich_sequence", "cat_text")
    return (*intervals, rich)


def pattern_table(p, path):
    layout = read_json(path / "patterns.json")
    train = read_products(path / "train_products.csv.gz")
    histories = [(encode_ratings(s.history.ratings), s.label == "RISK") for s in train]
    prevalence = sum(label for _, label in histories)/len(histories)
    chosen = {"HH", "HL", "LH", "LL", "LLL", "LHL", "HLL", "HLH"}
    rows = []
    for record in layout["patterns"]:
        name = record["pattern"]
        if name in chosen:
            matching = [label for sequence, label in histories if contains_pattern(sequence, name)]
            if len(matching) != record["support_count"]:
                raise ValueError(f"Pattern support mismatch for {name}")
            rate = sum(matching)/len(matching)
            rows.append((name, len(matching), percent(len(matching)/len(train),1), percent(rate,1), f"{rate/prevalence:.2f}"))
    p.table(("Pattern", "Matched n", "Support", "P(RISK | match)", "Lift"), rows, (76, 77, 72, 130, 65),
            f"First outer training fold only, {len(train):,} products. Lift divides conditional RISK rate by the training prevalence.")
    p.add("LL means at least two low reviews anywhere in the first ten. It substantially overlaps the low-count feature. "
          "LHL adds order by requiring a high review between two lows. These descriptive conditional rates motivate features and do not estimate incremental predictive value.")


def comparison_plot(path, contrasts):
    names = [name for name, _ in contrasts]
    values = np.array([float(r["delta_ap"]) for _, r in contrasts])
    lo, hi = (np.array([float(r[k]) for _, r in contrasts]) for k in ("ci_low", "ci_high"))
    fig, ax = plt.subplots(figsize=(8, 2.25), layout="constrained")
    ax.axvline(0, color="#8090a0", lw=.75)
    ax.errorbar(values, np.arange(len(values)), xerr=np.vstack((values-lo, hi-values)),
                marker="o", color="#345f9a", capsize=3, linestyle="none")
    ax.set(yticks=np.arange(len(values)), yticklabels=names, xlabel="Paired AP improvement over default J48")
    ax.invert_yaxis()
    fig.savefig(path)
    plt.close(fig)


def learning_summary(p, code):
    all_sizes = read_rows(code / "runs/study_v5_learning/learning.csv")
    table, means = [], {}
    for protocol, label, sizes in (("fixed_2022", "Fixed 2022+ test", (3836, 6544, 11430)),
                                   ("random_five", "Random 5-fold", (2500, 8000, 11000, 14000))):
        for n in sizes:
            group = by(all_sizes, design=protocol, fit=n)
            x, y = (average(group, f"{kind}_ap") for kind in ("base", "text"))
            means[protocol, n] = y - x
            table.append((label, f"{n:,}", f"{x:.4f}", f"{y:.4f}", signed(y-x)))
    p.table(("Learning protocol", "Fit n", "Base AP", "Text AP", "Text - Base"), table, (142, 57, 67, 67, 87),
            "Fixed 2022+ test uses three fit seeds. Random CV uses five outer folds.")
    p.add(f"The relative gain rose from {signed(means['random_five',2500])} to {signed(means['random_five',14000])} in random folds. "
          f"With the same 2022+ test throughout, the gap narrowed from {signed(means['fixed_2022',3836])} to "
          f"{signed(means['fixed_2022',11430])}. At roughly 11,000 training products, the random-fold gain was "
          f"{signed(means['random_five',11000])} AP. The gap at similar fit sizes is consistent with a time or cohort effect beyond sample size. "
          "The protocols also differ in training composition, so the comparison does not isolate a causal drift effect.")


def comparison_results(p, code, cv, old, j48, weka, baseline, metrics, bands, figures):
    work = read_rows(cv / "metrics.csv")
    contrasts = read_rows(old / "contrasts.csv")
    enriched = [r for r in work if r["repeat"] == "1"]
    lookup = {key: fold_rows(enriched, key) for key in (
        "log_base", "log_context", "log_text", "cat_base", "cat_context", "cat_text", "blend",
        "cat_text_rich_sequence")}
    for archived, original in zip(fold_rows(enriched, "j48"), j48, strict=True):
        np.testing.assert_allclose(float(archived["ap_risk"]), float(original["ap_risk"]), atol=1e-12)
    seq = sequence_results(code, baseline)
    p.section("4. Improvement of Results")
    p.sub("4.1 Methodology")
    p.add("<b>4.1.1 Logistic regression and CatBoost.</b> We fitted ridge Logistic on each representation with C in {0.05, 0.5, 5} "
          "selected within outer training. Annual evaluations fixed C at 0.5. The matched CatBoost comparator used 300 iterations, depth 4 "
          "and learning rate 0.05 with log-loss optimization (Pedregosa et al., 2011 and Prokhorenkova et al., 2018). "
          "The CatBoost promotion criterion was a gain of at least 0.003 AP with a positive lower confidence bound.")
    p.add("<b>4.1.2 Text stack.</b> We used 32,768 hash buckets per token space for word unigrams/bigrams and character 3-4-grams "
          "(Weinberger et al., 2009). The word views used all reviews, low-rated reviews, the most recent three and titles. "
          "A character view and five review-score summaries completed the ten text columns. A Logistic classifier generated each document score. A separate SGD log-loss model with product labels attached to each review generated the review scores. The training-only document selection tested "
          "(C, minimum document frequency) settings of (0.5, 3), (2, 3) and (2, 10). Two inner product folds supplied out-of-fold text scores "
          "for the final Logistic. A stack refitted on outer training scored the holdout (Wolpert, 1992).")
    p.add("<b>4.1.3 Sequence mining.</b> PrefixSpan maps stars 1-2 to L, 3 to M and 4-5 to H. A projected suffix index extends each prefix. "
          "The algorithm keeps length-2 or length-3 subsequences with at least 5% support, counting each matching training product once. "
          "Gaps are allowed. The program learned a separate vocabulary inside each outer training fold and encoded the surviving patterns as binary indicators "
          "(Pei et al., 2001). The rich-pattern sensitivity used the last five ratings, gap class at seven days, verification and adjacent variant changes. "
          "It kept at most 12 feature counts with at least 1% support, after screening ubiquitous low-lift patterns in training.")
    pattern_table(p, code / "runs/experiment_01/fold_01")
    p.add(f"The original PrefixSpan flags changed AP by {signed(seq[0]['delta_ap'])} {confidence(seq[0])} over CatBoost base "
          f"and by {signed(seq[1]['delta_ap'])} {confidence(seq[1])} over XGBoost base. The rich-pattern branch added "
          f"{signed(seq[2]['delta_ap'])} {confidence(seq[2])} to CatBoost text. Intervals are paired and corrected for fold reuse.")
    p.add("<b>4.1.4 Mixture, lean model and alerts.</b> The base-text mixture averaged the Base and Text probabilities with an inner-selected weight. "
          "Lean added three word scores to Pruned. Scaling their standardized columns by 0.5 made the effective ridge penalty four times stronger. "
          "The rank ensemble averaged the ranks of Logistic text and CatBoost text within each scored batch. The release used sigmoid calibration and either a "
          "0.25 cost cutoff or an explicit reviewer capacity.")

    p.sub("4.2 Comparison of Results")
    first = [("Default J48", j48), ("Weka SimpleLogistic", by(weka, model="simple_logistic")),
             ("Logistic base", lookup["log_base"]), ("Logistic context", lookup["log_context"]),
             ("Logistic text", lookup["log_text"]), ("CatBoost text", lookup["cat_text"])]
    a0 = average(j48, "ap_risk")
    p.table(("Common ten-fold model", "AP", "ΔAP vs J48", "RISK F1", "Fit ms"), [
        (label, f"{average(rs,'ap_risk'):.4f}", signed(average(rs,"ap_risk")-a0), f"{average(rs,'f1_risk'):.3f}", f"{average(rs,'fit_ms'):.1f}")
        for label, rs in first], (169, 57, 68, 65, 61), "Initial and improved classifiers on the same ten product folds.")
    temporal_models = [(key, row(metrics, origin="pooled", model=key, policy="ranking")) for key in ("base","text","mixture","lean")]
    temporal_base = float(temporal_models[0][1]["ap"])
    p.table(("Annual model", "Pooled AP", "ΔAP vs annual Base"), [
        (DISPLAY[key], f"{float(r['ap']):.4f}", signed(float(r["ap"])-temporal_base))
        for key, r in temporal_models], (158, 110, 152), "Later decisions used a separate annual protocol. Its reference is Logistic Base on the same years.")
    fold_size = {int(r["fold"]): (int(r["n_train"]), int(r["n_test"])) for r in lookup["log_text"]}
    for_ci = [{"repeat": 1, "model": name, "fold": int(r.get("fold", r.get("fold_id"))),
               "ap_risk": float(r["ap_risk"]), "n_train": fold_size[int(r.get("fold",r.get("fold_id")))][0],
               "n_test": fold_size[int(r.get("fold",r.get("fold_id")))][1]} for name, rs in first for r in rs]
    chart_pairs = [(name, first[0][0]) for name, _ in first[1:]]
    graph = [(r["candidate"], r) for r in paired_intervals(for_ci, chart_pairs)]
    comparison_plot(figures / "comparison.png", graph)
    p.figure(figures / "comparison.png", "AP gains over default J48 with paired, corrected 95% intervals.")
    direct = paired_intervals(for_ci, ((first[4][0], first[1][0]), (first[4][0], first[0][0])))
    pairs = [(f"{r['candidate']} vs {r['reference']}", r) for r in direct]
    pairs += [(label, effects(contrasts, name, base)) for label, name, base in (
        ("CatBoost text vs Logistic text", "cat_text", "log_text"),
        ("Logistic text vs Logistic base", "log_text", "log_base"),
        ("Logistic text vs Logistic context", "log_text", "log_context"),
        ("Logistic context vs Logistic base", "log_context", "log_base"))]
    p.table(("Comparison", "Pairs", "ΔAP", "Corrected 95% interval"), [
        (label, r["pairs"], signed(r["delta_ap"]), confidence(r)) for label, r in pairs],
        (182, 43, 67, 128), "Ten-fold Weka contrasts and 30 paired outer splits for matched Logistic and CatBoost.")

    p.section("5. Model Evaluation")
    p.sub("5.1 Performance Metrics")
    p.add("We report accuracy, precision, recall and F1 for RISK at cutoff 0.5. AP and ROC-AUC assess ranking without a cutoff. "
          "AP variation is the sample standard deviation across the ten test folds. Corrected intervals account for overlapping training sets "
          "(Nadeau &amp; Bengio, 2003).")
    classifiers = [("J48 default", j48), *[(label, by(weka, model=key)) for key, label in (
        ("step2_j48","J48 export"), ("intermediate_j48","J48 intermediate"), ("bagging_j48","Bagged J48"),
        ("rf_depth6","RandomForest depth 6"), ("simple_logistic","SimpleLogistic"),
        ("logistic","Weka Logistic"), ("logistic_ridge","Weka Logistic ridge"), ("selected","Weka inner-selected"))],
        *[(label, lookup[key]) for label, key in (("Logistic base","log_base"),("Logistic context","log_context"),
           ("Logistic text","log_text"),("CatBoost base","cat_base"),("CatBoost context","cat_context"),
           ("CatBoost text","cat_text"),("Rank ensemble","blend"))]]
    p.table(("Model", "Accuracy", "RISK P", "RISK R", "RISK F1", "AP ± SD", "ROC-AUC"), [
        (label, *(percent(average(rows,k),1) for k in ("accuracy","precision_risk","recall_risk")),
         f"{average(rows,'f1_risk'):.3f}", f"{average(rows,'ap_risk'):.3f} ± {stdev(float(r['ap_risk']) for r in rows):.3f}",
         f"{average(rows,'roc_auc'):.3f}") for label, rows in classifiers],
        (133, 69, 54, 55, 58, 108, 65), "Ten-fold classification and ranking metrics. The ensemble uses a 0.5 cutoff on mean percentile rank.")
    timed = []
    for label, rs in classifiers:
        common_stack = average(rs,"shared_text_ms")/1000 if "shared_text_ms" in rs[0] else 0
        fit_ms, score_ms = (average(rs,k) for k in ("fit_ms","score_ms"))
        if label == "Rank ensemble":
            fit_ms, score_ms = (sum(average(lookup[key],k) for key in ("log_text","cat_text"))
                                for k in ("fit_ms","score_ms"))
        timed.append((label, f"{fit_ms:,.1f}", f"{common_stack:.1f}" if common_stack else "-", f"{score_ms:,.1f}"))
    p.table(("Model", "Fit ms", "Shared text stack s", "Score ms"), timed, (161, 74, 104, 81),
            "Mean stage time per fold. Ensemble times sum its two components and exclude rank aggregation. Nested tuning is separate.")
    p.add("Stack time covers text feature construction shared by the text models. Fit and score measure the estimator stages. "
          "Weka fit starts after ARFF loading and score time covers a whole held-out fold. The binary sequence comparators and their timing appear in Appendix C.")

    p.sub("5.2 Analysis of Results")
    text_ap, initial_ap = (average(v, "ap_risk") for v in (lookup["log_text"], j48))
    gap = effects(contrasts,"cat_text","log_text")
    context = lookup["log_context"]
    ablation = read_rows(cv / "feature_ablation.csv")
    removed = by(ablation, group="recency", mode="leave_out")
    p.add(f"Logistic text reached AP {text_ap:.3f}, while default J48 reached {initial_ap:.3f}. The three-leaf export's training accuracy was "
          "close to the Weka models' held-out accuracies. AP exposed differences hidden by the majority NORMAL class and by score ties. "
          f"CatBoost text changed AP by {signed(gap['delta_ap'])} {confidence(gap)}. Its upper bound was below the 0.003 promotion margin.")
    p.add(f"Logistic text gained {signed(effects(contrasts,'log_text','log_base')['delta_ap'])} AP in 30 paired splits. Its shared text stack took "
          f"{average(lookup['log_text'],'shared_text_ms')/1000:.1f} s per fold. Logistic fit averaged "
          f"{average(lookup['log_text'],'fit_ms')/1000:.2f} s and CatBoost fit {average(lookup['cat_text'],'fit_ms')/1000:.1f} s. "
          f"Removing recency from Logistic context changed mean AP from {average(context,'ap_risk'):.4f} to {average(removed,'ap'):.4f}. "
          "The positive recency contribution motivated Pruned and the lean and mixture tests of text transfer.")
    slices = by(read_rows(old / "logistic_slices.csv"), model="log_text")
    grouped = by(slices, group="0–2") or by(slices, group="0-2")
    total = sum(int(x["n"]) for x in grouped)
    if not grouped:
        raise ValueError("Missing 0-2 low-rating Logistic slice")
    slice_prevalence = sum(int(x["risk"]) for x in grouped)/total
    p.add(f"The 0-2 low-rating slice covered {total:,} parents ({percent(total/17868,1)}). At cutoff 0.5 its mean RISK recall was "
          f"{percent(average(grouped,'recall_half'),1)}. The low-count prevalence in Figure 3 helps explain why aggregate results mask this slice. "
          f"Text reached AP {average(grouped,'ap'):.3f} in that slice at {percent(slice_prevalence,1)} prevalence. "
          "Appendix C compares a low-count specialist and explains two conditional recency coefficients.")
    budgets = read_rows(cv / "budget.csv")
    for_five, for_one = (by(budgets, model="log_text", budget=n) for n in (5,1))
    p.add(f"Top-1% precision was {percent(average(for_one,'precision'),1)}. The top 5% achieved "
          f"{percent(average(for_five,'precision'),1)} precision and {percent(average(for_five,'recall'),1)} recall. ")
    p.figure(figures / "capacity.png", "Logistic text minus Logistic base precision at the same review capacity.")
    measures = read_rows(code / "runs/study_v5_cv/capacity_ci.csv")
    diffs = [f"{signed(r['text_minus_base_precision'],3)} at {r['budget_pct']}%" for r in measures]
    p.add("The precision differences were " + ", ".join(diffs) + ". The paired 95% intervals included zero at 1% and 5% capacity.")
    op = read_json(old / "operation.json")
    pooled = row(read_rows(code / "runs/study_v5_review/annual_skill.csv"), origin="pooled", model="text")
    p.add(f"Raw and calibrated CV Brier scores were {op['calibration']['raw']['brier']:.4f} and "
          f"{op['calibration']['sigmoid']['brier']:.4f}. In the annual replay, sigmoid improved pooled log-loss skill from "
          f"{float(pooled['raw_log_loss_skill']):.3f} to {float(pooled['sigmoid_log_loss_skill']):.3f}. Calibration benefited the pooled temporal scores.")
    learning_summary(p, code)
    title = read_json(code / "runs/study_v3_transfer/manifest.json")["group_pooled_delta"]
    rnd = by(read_rows(code / "runs/study_v5_cv/random_five.csv"), fold="pooled")
    rnd_delta = float(row(rnd,model="text")["ap"]) - float(row(rnd,model="base")["ap"])
    p.add(f"The random five-fold gain of {signed(rnd_delta)} fell to {signed(title)} when entire title families were held out "
          f"({percent(1-title/rnd_delta,0)} smaller). Available training size alone does not explain how well review language transfers across products and years.")
    return work, contrasts, seq


def temporal(p, metrics, bands, cohorts, weights, figures):
    p.sub("5.3 Annual out-of-time protocol")
    p.add("Origins are 1 January UTC from 2016 through 2022. Fit uses labels with t15 before 1 January of the preceding year. "
          "Calibration uses products whose t10 falls in the intervening year and whose t15 precedes the origin. Test decisions run from the origin through the following year boundary. "
          "The final window extends from 1 January 2022 through the snapshot. The fitted model and its calibrator remain fixed in each test window (Tashman, 2000).")
    p.figure(figures / "timeline.png", "Outcome maturity (t15) governs fit and calibration. The decision date (t10) assigns each test product to one window.")
    p.add("Historical refits on three wider windows instead use labels through each origin. Appendix C compares both boundary choices on the same decisions. "
          "For the annual mixture, five fit-only out-of-fold predictions repeat text preprocessing and selection inside each complementary fold. "
          "We choose the smallest text weight in {0, 0.25, 0.5, 0.75, 1} within 0.001 AP of the best fit-only value. "
          "Prior studies used these dates, so the comparison is retrospective (Cawley &amp; Talbot, 2010).")
    years = list(range(2016, 2023))
    windows = [*years, "pooled"]
    year_label = lambda year: f"{year}+" if year == 2022 else str(year).capitalize()
    table, summary = [], []
    for year in windows:
        m = [row(metrics, origin=year, model=k, policy="ranking" if year == "pooled" else "sigmoid")
             for k in MODELS]
        if year == "pooled":
            fit = cal = w = "-"
        else:
            fit, cal = (f"{int(row(cohorts, origin=year, split=split)['n']):,}" for split in ("fit", "validation"))
            w = f"{float(row(weights, origin=year, selected=True)['weight']):.2f}"
        table.append((year_label(year), fit, cal, f"{int(m[0]['risk']):,}", f"{int(m[0]['n']):,}", w))
        summary.append((year_label(year), *(f"{float(model['ap']):.4f}" for model in m)))
    p.table(("Year", "Fit n", "Cal. n", "RISK n", "Test n", "Text weight"), table,
            (70, 70, 70, 70, 70, 70), "Class counts refer to held-out products. Fit and calibration are defined separately at each origin.")
    p.table(("Year", "Base", "Context", "Text", "Pruned", "Lean", "Mixture"), summary,
            (60, 60, 60, 60, 60, 60, 60), "AP by origin. Pooled figures are recomputed from all nonoverlapping held-out decisions.")
    count = {key: sum(float(row(bands, origin=y, candidate=key, reference="base", measure="ap")["delta"]) > 0
                      for y in years) for key in ("text","lean","mixture")}
    best = [max(MODELS, key=lambda name: float(row(metrics, origin=y, model=name, policy="sigmoid")["ap"])) for y in years]
    p.add(f"Text exceeded Base in {count['text']} of seven origins. Lean and the mixture exceeded Base in "
          f"{count['lean']} and {count['mixture']}, respectively. Year-specific comparisons use matched products. "
          "The highest AP by origin, from 2016 through 2022+, came from " + ", ".join(DISPLAY[k] for k in best) + ". "
          "Appendix C adjusts AP for prevalence and reports raw and calibrated probability skill separately.")

    p.sub("5.4 Paired temporal effects")
    pooled = lambda a, b: row(bands, origin="pooled", candidate=a, reference=b, measure="ap")
    rows = []
    for key, reference in [(k, "base") for k in MODELS[1:]] + [("mixture", "text")]:
        annual = [float(row(bands, origin=y, measure="ap", candidate=key, reference=reference)["delta"]) for y in years]
        rows.append((f"{DISPLAY[key]} vs {DISPLAY[reference]}", interval(pooled(key,reference)), signed(mean(annual))))
    p.table(("Comparison", "Pooled ΔAP and 95% interval", "Mean annual ΔAP"), rows, (155, 170, 95),
            f"Paired resampling within origins ({pooled('mixture','base')['months']} decision months, 1,000 draws). Mixture versus Base was the primary temporal contrast.")
    p.add("Pooled AP compares scores from different model vintages. The equally weighted mean of within-year effects checks sensitivity to pooling. "
          "The resampling preserves dependence inside a decision month and conditions on the fitted models (Künsch, 1989). The early origins have wide intervals.")
    blocks = [row(bands, origin=year, measure="ap", candidate="mixture", reference="base")["months"] for year in years]
    p.add(f"The numbers of observed decision months were {', '.join(blocks)} from 2016 through 2022+.")
    p.figure(figures / "forward_ap.png", "Paired AP difference and conditional 95% interval by origin. Base is the numeric Logistic model.")

    p.sub("5.5 Operating policy and coverage")
    p.add("We fit a sigmoid on logit-transformed scores from the held-out calibration cohort for each vintage "
          "(Platt, 1999 and Niculescu-Mizil &amp; Caruana, 2005). A false alert costs 1 and a missed RISK costs 3. "
          "The expected cost of alerting is 1−p and the expected cost of skipping is 3p. The two costs meet at p = 0.25 (Elkan, 2001).")
    policies = ("no_alerts", "alert_all", "pre2018", "archived_raw", "empirical", "top_5", "sigmoid")
    costs, load = [], []
    for year in years:
        options = {k: row(metrics, origin=year, model="text", policy=k) for k in policies}
        m = options["sigmoid"]
        extra = int(m["alerts"]) - int(options["pre2018"]["alerts"])
        costs.append((year_label(year), *(f"{float(options[k]['cost']):.3f}" for k in policies)))
        load.append((year_label(year), percent(float(m["prevalence"]), 1),
                     f"{float(options['empirical']['threshold']):.3f}", f"{int(m['alerts']):,}",
                     percent(float(m["alert_share"]),1), f"{extra:+,}"))
    p.table(("Year", "No alerts", "Alert all", "Pre-2018 raw", "CV raw", "Learned raw", "Top 5%", "Sigmoid"), costs,
            (51, 50, 49, 60, 50, 60, 51, 49), "Logistic text cost per held-out parent under each rule.")
    p.table(("Year", "RISK rate", "Learned raw cutoff", "Sigmoid alerts", "Test share", "Δ alert count"), load,
            (49, 59, 90, 82, 64, 76), "The last column subtracts the alert count under the pre-2018 raw cutoff.")
    first = {k: row(metrics, origin=2016, model="text", policy=k) for k in ("pre2018","archived_raw")}
    p.add(f"The pre-2018 raw cutoff ({float(first['pre2018']['threshold']):.4f}) was frozen on historical data before 2018. "
          f"The archived CV cutoff ({float(first['archived_raw']['threshold']):.4f}) came from the earlier random-fold study. "
          "The learned raw rule minimizes 3:1 cost in each vintage's calibration cohort. Top 5% fixes a review budget each year. "
          "Sigmoid applies 0.25 on calibrated probabilities. The no-alert and alert-all rules bound review volume.")
    paired = [row(bands, origin="pooled", measure="cost", candidate="sigmoid", reference=k)
              for k in ("pre2018", "archived_raw", "empirical", "no_alerts", "alert_all", "top_5")]
    names = dict(zip(policies, ("No alerts", "Alert all", "Pre-2018 raw", "Archived CV raw", "Vintage-learned raw", "Top 5%", "Sigmoid")))
    p.table(("Comparator", "Sigmoid minus comparator cost (95% interval)"), [
        (names[r["reference"]], interval(r)) for r in paired], (143, 277),
        "Pooled differences from the same test decisions. Negative values favor sigmoid. The learned raw interval spans zero.")
    p.figure(figures / "cost_savings.png", "Cost saved by the sigmoid policy compared with issuing no alerts, with paired 95% intervals by origin.")
    last = row(metrics, origin=2022, model="text", policy="sigmoid")
    p.add(f"In 2022+, the cutoff sent {int(last['alerts']):,} products to review "
          f"({percent(float(last['alert_share']),1)}), with precision {percent(float(last['precision']),1)} and "
          f"recall {percent(float(last['recall']),1)}. No alerts requires no review work. Top 5% enforces a lower workload. "
          "The cost rankings depend on the stated 3:1 losses and the capacity constraint.")
    return {r["reference"]: r for r in paired}

def coverage_section(p, code, annual, shadow):
    data = read_json(annual / "coverage.json")
    p.add(f"{data['complete']:,} of {data['parent_total']:,} valid parents have complete labels "
          f"({percent(data['complete']/data['parent_total'],1)} across the category). They represent "
          f"{percent(data['complete']/data['scorable_in_workspaces'],1)} of the {data['scorable_in_workspaces']:,} "
          "products with a scoreable history in the assembled workspaces. "
          f"The {data['unresolved']:,} remaining products have 10-14 observed reviews. Among those with 1-4 future reviews, "
          f"{sum(x['at_least_two_low'] for x in data['partial_by_exposure']):,} have already met the RISK condition. Other labels remain unresolved.")
    p.add(f"The median first-ten span was {shadow['incomplete_median_span_days']:.0f} days for unresolved parents and "
          f"{shadow['complete_median_span_days']:.0f} days for complete parents. Median scores from one descriptive numeric reference were "
          f"{shadow['incomplete_median_numeric_probability']:.3f} and {shadow['complete_median_numeric_probability']:.3f}, respectively. "
          f"The released calibrated bundle flagged {shadow['zero_followup_cost_alerts']:,} of {shadow['zero_followup']:,} parents with no observed future review "
          f"({percent(shadow['zero_followup_cost_alerts']/shadow['zero_followup'],1)}). This end-of-snapshot shadow exercise has no quality estimate for that group.")
    measures = by(read_rows(annual / "metrics.csv"), origin=2022, model="text", policy="sigmoid")[0]
    prior, operation = data["risk_complete"]/data["complete"], read_json(code / "runs/study_v3/operation.json")
    log_skill = 1 - operation["calibration"]["raw"]["log_loss"] / log_loss([0, 1], [prior, prior], sample_weight=[1-prior, prior])
    brier_skill = 1 - operation["calibration"]["raw"]["brier"] / (prior * (1-prior))
    p.add(f"Relative to a constant probability equal to each cohort's prevalence, raw Logistic text improved log loss by "
          f"{percent(log_skill,1)} in ten-fold CV and {percent(float(measures['log_loss_skill']),1)} in 2022+. "
          f"Brier skill was {percent(brier_skill,1)} and {percent(float(measures['brier_skill']),1)}. These are retrospective scoring baselines.")


def conclusions(p, code, work, contrasts, bands, policy, deployment, sequence):
    p.section("6. Conclusions")
    p.sub("Key findings and achievement of objectives")
    first_ap = average(by(work, repeat=1, model="log_text"), "ap_risk")
    j48 = average(by(work, repeat=1, model="j48"), "ap_risk")
    cat = effects(contrasts, "cat_text", "log_text")
    q2 = effects(contrasts, "log_text", "log_base")
    pooled = lambda model, baseline="base": row(bands, origin="pooled", measure="ap", candidate=model, reference=baseline)
    text, mixture, lean = (pooled(name) for name in ("text", "mixture", "lean"))
    cluster = read_json(code / "runs/study_v3_transfer/manifest.json")
    oracle = read_json(code / "runs/study_cv/oracle.json")
    p.add(f"<b>RQ1. Classifier and workflow.</b> Weka J48 obtained AP {j48:.3f}. Logistic text obtained AP {first_ap:.3f} on the same ten folds. "
          f"CatBoost text changed AP by {signed(cat['delta_ap'])} {confidence(cat)} over 30 paired splits, below the gain required for promotion. "
          f"Binary PrefixSpan changed CatBoost AP by {signed(sequence[0]['delta_ap'])} and XGBoost AP by {signed(sequence[1]['delta_ap'])}. "
          f"Rich sequence features changed CatBoost text AP by {signed(sequence[2]['delta_ap'])}. All three intervals include zero. "
          f"A stationary beta-binomial simulation produced mean AP {oracle['mean_ap']:.3f}. It is a reference under a model of product risk.")
    p.add(f"<b>RQ2. Text, transfer and later decisions.</b> Text added {signed(q2['delta_ap'])} AP in repeated random folds and "
          f"{signed(cluster['group_pooled_delta'])} pooled AP in the title-family holdout. Annual pooled contrasts over Base were "
          f"{interval(text)} for Text, {interval(mixture)} for Mixture and {interval(lean)} for Lean. "
          f"Lean and Mixture cleared the retrospective gate of +{PROMOTION:.3f} AP and a positive lower bound. "
          "The paired Lean–Mixture interval spans zero and extends below the −0.001 noninferiority margin.")
    p.add(f"<b>RQ3. Review policy.</b> Relative to issuing no alerts, the sigmoid cutoff lowered cost by "
          f"{abs(float(policy['no_alerts']['delta'])):.4f} per product. The reductions were "
          f"{abs(float(policy['pre2018']['delta'])):.4f} versus the frozen pre-2018 cutoff, "
          f"{abs(float(policy['archived_raw']['delta'])):.4f} versus the CV cutoff, and "
          f"{abs(float(policy['top_5']['delta'])):.4f} versus a 5% budget. "
          "At 5% capacity the random-fold queue reached 75.0% precision with 20.1% recall. The fixed cutoff needs enough staff to review variable alert volumes.")

    p.add("We implemented the full workflow from raw JSONL to a calibrated queue. It covers preprocessing, Weka and Python classifier implementation, "
          "PrefixSpan mining and evaluation under matched random folds and annual holdouts. The sequence branch did not improve the main scorer, "
          "and the annual interval for the full text increment includes zero.")

    p.sub("Release decision")
    random = by(read_rows(code / "runs/study_v5_cv/random_five.csv"), fold="pooled")
    rbase = float(row(random, model="base")["ap"])
    p.table(("Scorer", "Random-fold ΔAP", "Title-group ΔAP", "Annual ΔAP", "Decision"), [
        ("Full text", signed(q2["delta_ap"]), signed(cluster["group_pooled_delta"]), signed(text["delta"]),
         "Released. Evidence across random folds, title holdout and Gift Cards."),
        ("Lean", signed(float(row(random,model="lean")["ap"])-rbase)+" (5 folds)", "Not fitted",
         signed(lean["delta"]), "Prospective candidate. Positive temporal increment over full text."),
        ("Mixture", "Not fitted", "Not fitted", signed(mixture["delta"]),
         "Prospective candidate. Clears the primary temporal margin."),
    ], (64, 84, 72, 71, 129),
            "All gains are versus Base within the indicated protocol. The full-text random-fold result averages 30 paired outer splits.")
    cutoff = deployment["fit_t15_before_ms"]
    dates = read_rows(code / "data/prepared/product_dates.csv")
    boundary = sum(int(r["t10_ms"]) < cutoff <= int(r["t15_ms"]) for r in dates)
    omitted = len(dates) - deployment["fit_n"] - deployment["validation_n"]
    if boundary != omitted:
        raise ValueError("Unexpected release cohort boundary exclusions")
    p.add(f"The release retains the full Text scorer while both candidate gains are checked prospectively. It uses "
          f"{deployment['fit_n']:,} products with labels known before 1 January 2022 for fit and "
          f"{deployment['validation_n']:,} later decisions with mature outcomes for calibration ({len(dates)-omitted:,} total). "
          f"The {boundary:,} boundary products had decisions before the cutoff and outcomes after it. "
          "They were unavailable for fit and would violate the decision-date rule for calibration. "
          "The CLI supports both the calibrated cost cutoff and a capacity limit.")

    p.sub("Lessons learned")
    p.add("Low-review count carried much of the rating signal. Binary subsequences partly duplicated that information. Text improved the random-fold ranking, "
          "while its smaller annual gains made simpler scorers worth testing. The same AP can support very different alert volumes after calibration. "
          "Model selection, cost calibration and reviewer capacity answer different operational questions.")
    p.sub("Limitations")
    p.add("The retrospective date windows informed earlier design iterations. Conditional intervals do not account for retraining variability or dependence across decision months. "
          "Time to review 15 varies substantially. Products with incomplete follow-up remain outside the primary labeled cohort. "
          "Gift Cards is small and title groups only approximate product families. The 3:1 losses represent a decision assumption.")
    p.sub("Future work")
    p.add("1. Freeze Lean, Mixture and the promotion rule before scoring a future cohort.<br/>"
          "2. Monitor monthly prevalence, AP, calibration and alert load.<br/>"
          "3. Assess label maturity with censoring-aware evaluation or fixed-time windows.<br/>"
          "4. Test transfer across larger categories and known product families.<br/>"
          "5. Elicit staff-specific costs and validate the queue at a fixed review budget.")

def reproducibility(p, replay, posix):
    p.section("Appendix A. Reproducibility")
    p.sub("A.1 Environment and core commands")
    p.add("From the submission folder, enter code. Use Python 3.11 and a JDK 17 installation. Set JAVA_HOME to that installation and install the pinned dependencies. "
          "Run the example in PowerShell 7. Choose unused paths under local_runs. Prepared data, folds, verification records and trained artifacts are already included.")
    with_codes(p, [
        "Set-Location code",
        "py -3.11 -m venv .venv",
        '$env:JAVA_HOME = "C:/path/to/jdk-17"',
        "$py = './.venv/Scripts/python.exe'",
        "& $py -m pip install -r requirements.txt",
        "& $py fetch_data.py",
        "$cfg = '--config', 'config.appliances.json'",
        "$raw = '--raw', 'data/raw/Appliances.jsonl'",
        "& $py main.py prepare @raw @cfg --out local_runs/prepared",
        "$products = '--products', 'local_runs/prepared/products.csv.gz'",
        "& $py main.py evaluate @products @cfg --out local_runs/cv",
        "& $py main.py train @products @cfg --out local_runs/models",
    ])
    p.table(("Command", "Purpose", "Output"), [
        ("fetch_data.py", "Fetch and verify the pinned review corpus.", "Appliances.jsonl"),
        ("main.py prepare", "Clean reviews, form supervised examples and export metadata.", "products.csv.gz, data_profile.json and manifests"),
        ("main.py evaluate", "Create product folds and evaluate the default model registry.", "ARFF pairs, fold assignments, scores and metrics"),
        ("main.py evaluate-split", "Replay a supplied train/test pair.", "Fold metrics and predictions.csv"),
        ("main.py train", "Refit the requested models on the product table.", "Serialized models and model_metadata.json"),
        ("study_v5.py --verify", "Check annual cohorts, decisions and artifact hashes.", "Verification status"),
        ("study_v5_report.py", "Verify evidence and rebuild this report.", "report_reproduced.pdf in the next example"),
    ], (115, 145, 160), "Core command outputs. Keep a separate output path for each run.")
    p.add("The first ARFF command uses relative paths. The second resolves the same inputs and output root to absolute paths. "
          "Their prediction files can be compared by SHA-256.")
    with_codes(p, [
        "$fold = 'runs/experiment_01/fold_01'",
        "$tr = '--train', \"$fold/train_base.arff\"",
        "$te = '--test', \"$fold/test_base.arff\"",
        "$opts = '--input-format', 'arff', '--models', 'j48'",
        "& $py main.py evaluate-split @tr @te @opts @cfg --out local_runs/rel",
        "$tr = '--train', (Resolve-Path $tr[1]).Path",
        "$te = '--test', (Resolve-Path $te[1]).Path",
        "$out = Join-Path (Get-Location).Path 'local_runs/abs'",
        "& $py main.py evaluate-split @tr @te @opts @cfg --out $out",
        "Get-FileHash local_runs/rel/predictions.csv, $out/predictions.csv",
    ])
    p.add(f"The Windows replay compared relative and absolute prediction and queue JSON and both ARFF and prepared-product split files. "
          f"Each matched replay contained {replay['split_paths']['arff']['n']:,} held-out rows.")
    if posix and isinstance(posix["shell_check"], dict):
        environment = "Ubuntu WSL" if posix["linux_executed"] else "Git sh on Windows"
        p.add(f"The POSIX launcher also ran on {environment} from outside the code directory. It matched the direct Python ARFF prediction file byte for byte "
              f"({posix['shell_check']['n']:,} rows). Both Weka binaries and the calibrated prediction and queue passed there.")

    p.sub("A.2 Implementation excerpts")
    p.add("The extracts show the main data handoffs. Section 3.2 gives the ARFF header and rows. "
          "The loader and score functions are in models.py, and the Weka fits are in study_weka.py.")
    with_codes(p, [
        "# ARFF generation (evaluation.py and features.py)",
        'write_arff(out / "train_base.arff", feature_names, x_train, y_train)',
        "# Weka candidate called through the Python wrapper (study_weka.py)",
        'data = Loader(classname="weka.core.converters.ArffLoader")',
        'train_data = data.load_file(str(arff_path))',
        'train_data.class_is_last()',
        'tree = fit("step2_j48", train_data)',
        'logistic = fit("simple_logistic", train_data)',
        "# Pattern learning uses training histories (prefixspan.py)",
        'sequences = [encode_ratings(ratings) for ratings in training_ratings]',
        'patterns = mine_patterns(sequences, min_support=.05,',
        '                         min_length=2, max_length=3)',
    ])
    p.sub("A.3 Released prediction and queue")
    with_codes(p, [
        "& $py study_v5.py --verify runs/study_v5",
        "& $py study_model.py predict --policy cost",
        "$history = Get-Content data/demo_text_history.json -Raw",
        "$batch = '[' + $history + ']'",
        "Set-Content local_runs/batch.json $batch -Encoding utf8",
        "queueArgs = '--input', 'local_runs/batch.json'",
        "& $py study_model.py queue @queueArgs --limit 1 --policy cost",
        "& $py study_v5_report.py --output local_runs/report_reproduced.pdf",
    ])
    p.table(("Input keys", "Contract"), [
        ("parent_asin, asin, user_id", "Nonempty IDs. The same parent identifies all ten records."),
        ("rating, timestamp", "Integer stars 1–5 and strictly increasing UTC milliseconds."),
        ("title, text, verified_purchase", "Optional review title, body and Boolean verification."),
    ], (161, 259), "Prediction accepts a ten-review JSON array. The queue accepts an array of these histories.")
    p.table(("Artifact", "Role"), [
        ("DECISIONTREE.model", "Weka J48 with a trained ARFF header"),
        ("WEKA_LOGISTIC.model", "Weka SimpleLogistic with a trained ARFF header"),
        ("LOGISTIC_TEXT.joblib", "Released standardized Logistic estimator"),
        ("REVIEW_TEXT_STACK.joblib", "Released fitted encoders and text estimators"),
        ("metadata.json", "Checksums, sigmoid parameters, thresholds and cohort fingerprints"),
    ], (184, 236), "Weka binaries are under runs/study_v3_weka. Deployment files are under runs/study_v5/deployment.")
    p.add("Directory names record the study iteration. study_v3_weka holds the Weka artifacts, study_v5 holds the annual replay and shipped deployment, "
          "and study_v5_report.py is the report builder. The README maps the names to the current workflow.")
    p.table(("Rank", "Demo product", "Calibrated score", "Selected"), [
        (r["rank"], r["parent_asin"], f"{r['p_risk']:.6f}", str(r["selected"]).lower()) for r in replay["queue"]["items"]
    ], (57, 105, 130, 128), "Verified queue example with limit 1. Identical scores resolve in parent ID order.")

    p.section("Appendix B. Team Contributions")
    p.add("The task and cross-review assignments are proposed for team confirmation. "
          "The source modules point to the corresponding work.")
    p.table(("Member", "Proposed responsibility", "Modules and proposed reviewer"), [
        (MEMBERS[0][0]+" ("+MEMBERS[0][1]+")",
         "Technical lead. Define the prediction horizon and leakage controls, design cross-fitted text and model comparisons, lead the annual validation, choose calibration and queue rules, and integrate the report.",
         "study_features.py, study_experiment.py, study_v5.py, study_model.py, study_v5_report.py. Cross-review by Trí and Dũng."),
        (MEMBERS[1][0]+" ("+MEMBERS[1][1]+")",
         "Own ingestion, cleaning, product grouping, feature tables, data quality audits and reproducibility of the prepared corpus.",
         "fetch_data.py, preparation.py, revision_data.py, features.py and study_v5_report_support.py (raw field audit). Cross-review by Khôi."),
        (MEMBERS[2][0]+" ("+MEMBERS[2][1]+")",
         "Own ARFF serialization and Weka integration checks, inspect the baseline tree and review the submission artifacts. Proposed owner for the clean ZIP replay.",
         "data_io.py, models.py, study_weka.py and study_v5_replay.py. Cross-review by Khôi."),
    ], (103, 160, 157), "Proposed responsibilities and cross-review assignments.")
    p.add("The clean ZIP replay is documented in Appendix A. Individual replay and cross-review attribution is pending confirmation.")

def appendix_diagnostics(p, code, shadow, old, contrasts, figures, baseline):
    p.section("Appendix C. Additional diagnostics")
    p.sub("C.1 Cohort sensitivity and normalized annual results")
    skills = read_rows(code / "runs/study_v5_review/annual_skill.csv")
    normalized, calibration = [], []
    for period in [*range(2016, 2023), "pooled"]:
        models = [row(skills, origin=period, model=k) for k in ("base", "context", "text", "mixture")]
        text = models[2]
        label = f"{period}+" if period == 2022 else str(period).capitalize()
        normalized.append((label, percent(float(text["prevalence"]), 1),
                           *(f"{float(model['ap_normalized']):.3f}" for model in models)))
        calibration.append((label, *(f"{float(text[f'{kind}_{key}_skill']):.3f}"
                                     for key in ("log_loss", "brier") for kind in ("raw","sigmoid"))))
    p.table(("Origin", "RISK rate", "Base", "Context", "Text", "Mixture"), normalized, (70,70,70,70,70,70),
            "AP normalized by prevalence, calculated as (AP − prevalence) / (1 − prevalence).")
    p.table(("Origin", "Raw log-loss skill", "Sigmoid log-loss skill", "Raw Brier skill", "Sigmoid Brier skill"),
            calibration, (58,89,96,86,91), "Logistic text skill relative to the prevalence-only prediction for each test cohort.")

    transfer = code / "runs" / "study_v3_transfer"
    calendar = read_rows(transfer / "calendar.csv")
    windows = ("2018-2019", "2020-2021", "2022+")
    old_t = {"2018-2019": 2018, "2020-2021": 2020, "2022+": 2022}
    fixed = read_rows(code / "runs/study_v4/metrics.csv")
    out = []
    for window in windows:
        archived_window = window.replace("-", "\u2013")
        b = row(calendar, kind="disjoint", window=archived_window, model="log_base")
        t = row(calendar, kind="disjoint", window=archived_window, model="log_text")
        fb = row(fixed, origin=old_t[window], model="log_base", policy="empirical")
        ft = row(fixed, origin=old_t[window], model="log_text", policy="empirical")
        out.append((window, f"{int(b['test']):,}", f"{float(b['ap_risk']):.4f}", f"{float(t['ap_risk']):.4f}",
                   signed(float(t["ap_risk"])-float(b["ap_risk"])), signed(float(ft["ap"])-float(fb["ap"]))))
    p.table(("Window", "n", "Refit base", "Refit text", "Refit ΔAP", "Fixed-vintage ΔAP"), out,
            (87, 48, 63, 62, 65, 95), "Sensitivity using the same three disjoint decision windows. The refit uses labels maturing until the origin. The fixed-vintage fit stops one January earlier.")
    old_rate = float(row(calendar, kind="disjoint", window="2022+", model="log_text")["frozen_alert_share"])
    fixed_rate = float(row(fixed, origin=2022, model="log_text", policy="v3_fixed")["alert_share"])
    p.add(f"In 2022+, the pre-2018 raw cutoff alerted {percent(old_rate,1)} under the refit protocol and "
          f"{percent(fixed_rate,1)} under the fixed-vintage protocol. The models used different fit boundaries.")
    p.figure(figures / "weights.png", "Held-out AP at each weight, expressed relative to w=0. The marked weight was chosen using fit-only out-of-fold scores.")
    swap = read_rows(code / "runs/study_v5_review/month_swap.csv")[0]
    p.add(f"In the 2022+ sensitivity, swapping mixture and base scores together within each of {swap['months']} decision months "
          f"gave a two-sided Monte Carlo p-value of {float(swap['p_two_sided']):.3f} over {int(swap['draws']):,} draws "
          f"for an observed {signed(swap['d_ap'])} AP change. This comparison assumes the scoring labels are exchangeable at the month-block level (Canay et al., 2017).")
    time_effects = read_rows(transfer / "intervals.csv")
    time_readout = []
    for key, label in (("log_with_time", "decision date"), ("log_decay", "time decay"), ("log_catalog", "catalog context")):
        trial = row(time_effects, candidate=key, kind="overlapping", window=2021)
        time_readout.append(f"{label} {signed(trial['delta_ap'])} [{signed(trial['lower'])}, {signed(trial['upper'])}]")
    keep(p, lambda: p.add("On the exploratory 2021 cutoff, changes over refit Logistic text were " + ", ".join(time_readout) + "."))
    curve = read_rows(code / "runs/study_v5_learning/learning.csv")
    fit_stability = read_rows(code / "runs/study_v5_learning/fit_sensitivity.csv")
    rows = []
    for name, label in (("fixed_2022", "Same 2022+ test, 3 seeds"), ("random_five", "Random 5-fold CV")):
        group = by(curve, design=name)
        shown = (3836,6544,11430) if name == "fixed_2022" else (2500,8000,11000,14000)
        for n in sorted({int(r["fit"]) for r in group} - set(shown)):
            subset = by(group, fit=n)
            a, b = (average(subset, f"{key}_ap") for key in ("base", "text"))
            rows.append((label, f"{n:,}", f"{a:.4f}", f"{b:.4f}", signed(b-a)))
    p.table(("Learning-curve protocol", "Fit n", "Base AP", "Text AP", "ΔAP"), rows,
            (164, 57, 64, 64, 71), "Additional sample sizes complement the main learning-curve results in Section 5.2.")
    gaps = [float(r["mixture_minus_base"]) for r in fit_stability]
    p.add(f"With 6,544 fit products and the same 2022+ test, mixture changes over base across three training draws ranged from "
          f"{signed(min(gaps))} to {signed(max(gaps))}. The model selection and text fitting are repeated for each draw. This range describes training sensitivity.")
    random = by(read_rows(code / "runs/study_v5_cv/random_five.csv"), fold="pooled")
    groups = read_rows(transfer / "clusters.csv")
    grouped = read_json(transfer / "manifest.json")
    rb, rt = (float(row(random, model=k)["ap"]) for k in ("base", "text"))
    p.add(f"Random five-fold pooled text versus base was {rt:.4f} versus {rb:.4f}. Title-group five-fold pooled ΔAP was "
          f"{signed(grouped['group_pooled_delta'])}; its mean-fold ΔAP was "
          f"{signed(average(by(groups,model='log_text'),'ap_risk') - average(by(groups,model='log_base'),'ap_risk'))}. "
          f"Random five-fold pooled AP was {float(row(random, model='pruned')['ap']):.4f} for pruned and {float(row(random, model='lean')['ap']):.4f} for lean. "
          "Group membership is an unsupervised approximation to product families.")
    specialist = read_json(code / "runs/study_v5_cv/specialist_summary.json")
    p.add(f"Within the same {specialist['n']:,} products having 0-2 historical low ratings, general Logistic text obtained "
          f"AP {specialist['general_ap']:.4f} and a Logistic specialist head obtained {specialist['specialist_ap']:.4f}. "
          f"The paired difference interval was [{signed(specialist['delta_low'])}, {signed(specialist['delta_high'])}]. "
          "Both heads used the common outer train's text stack.")
    pruned = effects(contrasts, "pruned_four_views", "log_text")
    variants = read_rows(old / "variant_metrics.csv")
    paired = read_rows(code / "runs/study_v5_review/four_view_interval.csv")[0]
    p.add(f"The four-view trial shortened average stacking from {average(by(variants,model='log_text'),'seconds'):.1f} s to "
          f"{average(by(variants,model='pruned_four_views'),'seconds'):.1f} s per fold. Its corrected ΔAP interval {confidence(pruned)} "
          f"summarizes the repeated cross-validation trials. On the ten common folds, the reproduced paired mean ΔAP was "
          f"{signed(paired['mean_ap_difference'])}, with a one-sided 95% lower bound of {signed(paired['lower_one_sided_95'])} "
          f"from resampling parents within folds. The faster design {'cleared' if paired['passes'] == 'True' else 'fell short of'} the -0.001 margin in this conditional comparison.")
    lean = read_rows(code / "runs/study_v5_pairs/lean.csv")
    p.add(f"On pooled annual predictions, lean changes relative to text and the mixture were {interval(row(lean, reference='text'))} "
          f"and {interval(row(lean, reference='mixture'))}, respectively. These month-paired intervals provide a separate noninferiority check using the same -0.001 margin.")
    ext_dir = code / "runs/study_v3_external"
    external = read_json(ext_dir / "manifest.json")
    ext_scores = read_rows(ext_dir / "metrics.csv")
    jb, jt = (float(row(ext_scores, model=name)["ap_risk"]) for name in ("log_base", "log_text"))
    oracle = read_json(code / "runs/study_cv/oracle.json")
    p.add(f"On Gift Cards, the frozen Appliances models reached {jb:.3f} AP for base and {jt:.3f} for text "
          f"({external['risk']} positives among {external['products']} products). The paired difference was {signed(jt-jb)} "
          f"with 95% interval [{signed(external['delta_ap_ci'][0])}, {signed(external['delta_ap_ci'][1])}]. "
          "A fitted beta-binomial reference simulated "
          f"mean AP {oracle['mean_ap']:.3f} under a stationary product risk, a model-based diagnostic for the Appliances task.")
    signs = read_rows(code / "runs/study_v5_cv/coefficient_signs.csv")
    p.table(("Feature", "Standalone β", "Conditional β", "Correlation with mean rating"), [
        (r["feature"].replace("_", " "), signed(r["standalone_coef"],3), signed(r["archived_adjusted_coef"],3),
         f"{float(r['correlation_mean_rating']):.3f}") for r in signs], (126, 72, 76, 146),
        "Coefficients per standardized unit. Recency summaries overlap with global ratings and streak statistics, so conditional and marginal signs may differ.")
    p.sub("C.2 Sequence runs, embedding comparison and secondary effects")
    predictions = read_rows(code / "runs/experiment_01/predictions.csv")
    legacy = []
    for label, key in (("CatBoost", "catboost"), ("CatBoost + PrefixSpan", "catboost_prefixspan"),
                       ("XGBoost", "xgboost"), ("XGBoost + PrefixSpan", "xgboost_prefixspan")):
        folds = by(baseline, model=key)
        auc = []
        for fold in folds:
            test = by(predictions, model=key, fold_id=fold["fold_id"])
            auc.append(roc_auc_score([int(r["y_true"]) for r in test], [float(r["p_risk"]) for r in test]))
        legacy.append((label, f"{average(folds,'accuracy'):.3f}", f"{average(folds,'precision_risk'):.3f}",
                       f"{average(folds,'recall_risk'):.3f}",
                       f"{mean(2*float(r['tp'])/(2*float(r['tp'])+float(r['fp'])+float(r['fn'])) for r in folds):.3f}",
                       f"{average(folds,'ap_risk'):.3f} ± {stdev(float(r['ap_risk']) for r in folds):.3f}",
                       f"{mean(auc):.3f}"))
    p.table(("Classifier", "Acc.", "RISK P", "RISK R", "RISK F1", "AP ± SD", "ROC-AUC"), legacy,
            (133, 48, 54, 54, 58, 80, 62), "Original binary sequence-feature comparison in the ten common folds.")
    p.table(("Classifier", "Fit ms", "Score ms", "Pattern + score ms/parent"), [
        (label, f"{average(folds,'fit_ms'):,.1f}", f"{average(folds,'predict_ms'):,.1f}",
         f"{average(folds,'sequence_plus_predict_ms_per_product'):.4f}" if "prefixspan" in key else "-")
        for label, key in (("CatBoost","catboost"), ("CatBoost + PrefixSpan","catboost_prefixspan"),
                          ("XGBoost","xgboost"), ("XGBoost + PrefixSpan","xgboost_prefixspan"))
        for folds in [by(baseline,model=key)]
    ], (135,72,73,140), "The separate combined stage includes the pattern transformation at prediction time.")

    mini = read_rows(code / "runs/study_v3_minilm/metrics.csv")
    prepared = code / "runs/study_v5_minilm_review"
    mini_folds, mini_intervals = (read_rows(prepared / f"{name}.csv") for name in ("folds", "intervals"))
    mini_config = read_json(prepared / "manifest.json")
    short_rows = [{"repeat":int(r["repeat"]), "fold":int(r["fold"]), "model":r["model"],
                   "ap_risk":float(r["ap_risk"]), "n_train":int(r["n_train"]), "n_test":int(r["n_test"])}
                  for r in mini]
    short = paired_intervals(short_rows, [("context_embedding","context")])[0]
    combined = [("Short input, direct vector", f"{average(by(mini,model='context_embedding'),'ap_risk'):.4f}",
                 f"{signed(short['delta_ap'])} {confidence(short)}")]
    for key, label in (("context","Numeric context"), ("direct","Extended input, direct vector"),
                       ("stack","Extended input, stacked score")):
        if key == "context":
            paired = "-"
        else:
            r = row(mini_intervals, candidate=key, reference="context")
            paired = f"{signed(r['mean_ap_difference'])} [{signed(r['lower_95'])}, {signed(r['upper_95'])}]"
        combined.append((label, f"{average(mini_folds,f'{key}_ap'):.4f}", paired))
    p.table(("MiniLM representation", "Mean AP", "ΔAP vs context and 95% interval"),
            combined, (165, 62, 193),
            "Same ten product folds. The short-input comparison uses a corrected interval. Extended-input intervals resample parents within folds.")
    p.add(f"The short input used three recent titles and one body at 48 tokens. The extended input covers excerpts of all ten reviews "
          f"(at most {mini_config['max_tokens']} tokens, median {mini_config['median_tokens']:.0f}). "
          "With the extended input the direct 384-dimensional vector lowered AP. The out-of-fold Logistic score from the same vector improved AP in these random folds "
          f"(Wang et al., 2020 and Wolpert, 1992). Encoding took {mini_config['encode_seconds']:.0f} s on the benchmark host.")
    negs = [("Sequence (rich)", "cat_text_rich_sequence", "cat_text"), ("Complaint score", "complaints", "log_text"),
            ("Lexicon counts", "lexicon", "log_text"), ("Partial-outcome model", "binomial_partial", "binomial_base"),
            ("Pruned + four views", "pruned_four_views", "log_text")]
    p.table(("Secondary branch", "ΔAP", "Corrected 95% interval"), [
        (name, signed(r["delta_ap"]), confidence(r)) for name, a, b in negs for r in [effects(contrasts, a, b)]
    ], (171, 70, 179), "Secondary feature and outcome experiments on paired product folds.")

    p.sub("C.3 Incomplete windows at the snapshot")
    p.table(("Observed future reviews", "Products", "Confirmed RISK", "Status AUC"), [
        (r["exposure"], f"{r['n']:,}", r["confirmed"], f"{r['auc']:.3f}" if r['auc'] is not None else "-")
        for r in shadow["matched_exposures"]
    ], (132, 83, 108, 97), "Within each exposure count, AUC compares already confirmed positives with products still unresolved.")
    p.add("The partial label measures current status. Products with four future reviews have more opportunities to reach two lows than products with two. "
          "Products with zero or one future review cannot yet confirm RISK.")
    calibration_rows = read_rows(code / "runs/study_v5/deployment_validation.csv")
    max_calibrated = max(float(r["sigmoid"]) for r in calibration_rows)
    tail = [float(r["p_risk"]) for r in shadow["top_10"]]
    above = sum(score > max_calibrated for score in tail)
    p.table(("Anonymous ranks", "Score range", "Above 0.25", "Beyond calibration score range"), [
        ("1–10", f"{min(tail):.4f} to {max(tail):.4f}", sum(score >= .25 for score in tail), above)
    ], (79, 107, 74, 160), "Highest ten scores in the unlabeled group with zero observed follow-up.")
    p.add(f"The largest fitted sigmoid score in the labeled calibration cohort was {max_calibrated:.4f}. "
          f"{above} of the ten shadow scores were beyond that observed range. The number above the observed range describes support, and the shadow group has no complete labels. "
          "Cross-validation yielded about 93% observed precision for the selected top 1%. "
          "That group average estimates precision at a budget and provides no accuracy estimate for an individual shadow product. "
          "Use the shadow scores to order an illustrative review queue.")

def with_codes(p, lines):
    keep(p, lambda: p.code("\n".join(lines)))


def report(code, output):
    runs = code / "runs"
    annual = runs / "study_v5"
    check_dir = {part: runs / f"study_v5_{part}" for part in SETTINGS}
    verify_evidence(code, annual)
    for part, path in check_dir.items():
        verify_checks(code, path, part)
    replay_path = runs / "study_v5_replay" / "verification.json"
    verified = verify_replay(code, replay_path)
    posix_path = runs / "study_v5_posix" / "verification.json"
    posix_replay = verify_replay(code, posix_path) if posix_path.is_file() else None
    review = runs / "study_v5_review"
    verify_review(code, review, "review")
    verify_review(code, runs / "study_v5_minilm_review", "minilm")
    cv, old, wk_dir = (runs / s for s in ("study_cv", "study_v3", "study_v3_weka"))
    metrics, bands, cohorts, weights = (read_rows(annual / f"{name}.csv") for name in ("metrics", "intervals", "cohorts", "weights"))
    source = read_json(code / "data/prepared/data_profile.json")
    wk = read_json(wk_dir / "manifest.json")
    shadow = read_json(check_dir["shadow"] / "shadow.json")
    deployment = read_json(annual / "deployment/metadata.json")
    historical = read_rows(cv / "metrics.csv")
    baseline = read_rows(runs / "experiment_01/metrics_by_fold.csv")
    raw, weka = verify_report_evidence(code)
    j48 = fold_rows(by(historical, repeat=1), "j48")
    source_j48 = sorted(by(baseline, model="j48"), key=lambda r: int(r["fold_id"]))
    for record, original in zip(j48, source_j48, strict=True):
        np.testing.assert_allclose(float(record["ap_risk"]), float(original["ap_risk"]), atol=1e-12)
        record.update(fit_ms=original["fit_ms"], score_ms=original["predict_ms"])
    first_ap = average(by(historical, repeat=1, model="log_text"), "ap_risk")
    j48_ap = average(j48, "ap_risk")
    text_ci, cat = (effects(read_rows(old / "contrasts.csv"), a, b)
                    for a, b in (("log_text", "log_base"), ("cat_text", "log_text")))
    text_forward = row(bands, origin="pooled", candidate="text", reference="base", measure="ap")
    cost = row(bands, origin="pooled", candidate="sigmoid", reference="no_alerts", measure="cost")
    rich = effects(read_rows(old / "contrasts.csv"), "cat_text_rich_sequence", "cat_text")
    p = StudyPaper()
    p.styles["body"].leading = 12.7
    p.styles["body"].spaceAfter = 6
    p.styles["cell"].leading = p.styles["header"].leading = 10.3
    p.styles["reference"].fontSize = 9.5
    p.styles["reference"].leading = 11.5
    p.styles["reference"].spaceAfter = 5
    p.styles["cover"].spaceAfter = 8
    p.add(small_caps(TITLE, 18), "cover")
    p.story.append(Table([[
        Paragraph("<b>Course:</b> IT160IU – Data Mining", p.styles["author"]),
        Paragraph('<para align="right"><b>Semester:</b> Fall 2026</para>', p.styles["author"]),
    ]], colWidths=[p.width*.63, p.width*.37], hAlign="LEFT", spaceAfter=8, style=[
        ("LEFTPADDING", (0,0), (-1,-1), 0),
        ("RIGHTPADDING", (0,0), (-1,-1), 0),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ("LINEBELOW", (0,0), (-1,0), .45, "#a5adb8"),
    ]))
    p.story.append(Table([[Paragraph(f"<b>{escape(name)}</b><br/>{sid}", p.styles["author"]) for name, sid in MEMBERS]],
                         colWidths=[p.width/3]*3, hAlign="LEFT", style=[("LEFTPADDING", (0,0), (-1,-1), 0)]))
    p.add("ABSTRACT", "abstract_head")
    repo = REPOSITORY_URL.removesuffix(".git")
    p.add(f"We used the first ten reviews of an Amazon appliance to predict whether at least two of the next five would receive one or two stars. "
          f"Of {source['products_used']:,} products with complete follow-up, {source['risk_count']:,} were positive. "
          f"On ten common folds, Weka J48 reached average precision (AP) {j48_ap:.3f} and Logistic regression with cross-fitted text reached {first_ap:.3f}. "
          f"Matched CatBoost changed AP by {signed(cat['delta_ap'])} in 30 paired splits. Rich sequence features changed AP by {signed(rich['delta_ap'])}. "
          f"Text improved AP over numeric inputs by {signed(text_ci['delta_ap'])} in repeated cross-validation and by {interval(text_forward)} in the pooled annual replay. "
          f"At a 3:1 miss-to-false-alert cost ratio, calibration and a 0.25 cutoff saved {abs(float(cost['delta'])):.4f} cost units per product versus no alerts. "
          f'The code is available at: <link href="{repo}" color="#173e76"><font size="7.6">{repo}</font></link>.', "abstract")
    with TemporaryDirectory(prefix="study-v5-figures-") as directory:
        figures = Path(directory)
        cohort_figures(figures, bands, read_rows(check_dir["cv"] / "capacity_ci.csv"),
                       read_rows(annual / "test_weight_curve.csv"), weights)
        examples = introduction(p, code, source, old, figures, read_products(code / "data/prepared/products.csv.gz"), raw)
        weka_section(p, code, wk, j48, weka, examples)
        work, contrasts, sequence = comparison_results(p, code, cv, old, j48, weka, baseline, metrics, bands, figures)
        policy = temporal(p, metrics, bands, cohorts, weights, figures)
        p.add("<b>Label coverage.</b>")
        coverage_section(p, code, annual, shadow)
        conclusions(p, code, work, contrasts, bands, policy, deployment, sequence)
        p.section("7. References")
        for entry, url in REFERENCES:
            keep(p, lambda: p.add(f'{escape(entry)} <link href="{escape(url, quote=True)}" color="#173e76">{escape(url)}</link>', "reference"))
        reproducibility(p, verified, posix_replay)
        appendix_diagnostics(p, code, shadow, old, contrasts, figures, baseline)
        p.build(output, TITLE)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "report.pdf")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        report(args.code.resolve(), args.output.resolve())

