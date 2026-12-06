"""Build the paper from verified matched comparisons and v3 audit artifacts."""
import argparse
from html import escape
import json
from pathlib import Path
from statistics import mean, stdev

from reportlab.platypus import PageBreak, Paragraph, Table

from build_report import MEMBERS, WIDTH, fmt, percent, small_caps
from data_io import read_json, read_products
from revision_experiment import ROOT, paired_intervals, read_rows
from revision_report import Paper, REFERENCES, REPOSITORY_URL
from study_report import STUDY_REFERENCES, average, by, confidence, effects, format_arff, keep, signed

DISPLAY = {"j48":"Weka J48", "step2_j48":"J48 export procedure", "selected":"Weka nested selector", "simple_logistic":"Weka SimpleLogistic",
           "bagging_j48":"Weka Bagging(J48)", "log_base":"Logistic base", "log_context":"Logistic context", "log_text":"Logistic text",
           "cat_base":"CatBoost base", "cat_context":"CatBoost context", "cat_text":"CatBoost text", "blend":"Rank blend",
           "weka_selected":"Weka nested selector", "cat_text_tuned":"Tuned CatBoost text", "cat_text_catalog":"Text + catalog",
           "cat_text_rich_sequence":"Text + sequences", "binomial_base":"Complete count", "binomial_partial":"Partial count",
           "binomial_text":"Text count", "pruned":"Pruned numeric + full text", "pruned_numeric":"Pruned numeric", "drop_review_group":"Drop review-score block",
           "pruned_four_views":"Pruned + four word views", "complaints":"Full text + complaint score", "lexicon":"Full text + lexicon",
           "lean_complaints":"Pruned + complaints/lexicon", "interactions_fixed":"Low-count interactions",
           "interactions_regularized":"Interactions + regularization search", "joint_numeric_text":"Joint numeric + TF-IDF"}

PEDREGOSA = ("Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., "
             "Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., &amp; Duchesnay, É. (2011). "
             "Scikit-learn: Machine learning in Python. JMLR, 12, 2825–2830.")


def display(name):
    return DISPLAY.get(name, name.replace("_", " "))


def comparison_table(p, contrasts, caption):
    def pvalue(x):
        return "<0.001" if float(x)<.001 else fmt(x,3)
    p.table(("Candidate vs reference", "Pairs", "Δ AP", "Nominal 95% CI", "Raw p", "Holm p"),
            [(f"{display(r['candidate'])} vs {display(r['reference'])}",r["pairs"],signed(r["delta_ap"]),confidence(r),
              pvalue(r["p_raw"]),pvalue(r["p_holm"])) for r in contrasts],
            (166,32,47,83,46,46),caption)


def results(p, cv, wk, main):
    p.sub("4.2 Matched comparisons")
    first = by(read_rows(cv/"metrics.csv"),repeat=1)
    weka = read_rows(wk/"metrics.csv")
    old_j48 = by(read_rows(cv.parent/"revision_weka/summary.csv"),model="j48")[0]
    j48 = by(first,model="j48")
    rows = [("Weka", "Weka J48 (default)", mean(float(r["ap_risk"]) for r in j48), stdev(float(r["ap_risk"]) for r in j48),
             *(float(old_j48[k]) for k in ("roc_auc","accuracy","f1_risk","fit_ms","predict_ms")))]
    for model in ("step2_j48","selected","simple_logistic","bagging_j48"):
        vals = by(weka,model=model)
        rows.append(("Weka",display(model),average(vals,"ap"),stdev(float(r["ap"]) for r in vals),
                     *(average(vals,k) for k in ("roc_auc","accuracy","f1_risk","fit_ms","score_ms"))))
    for model in ("log_base","log_context","log_text","cat_base","cat_context","cat_text","cat_text_tuned","blend"):
        vals=by(first,model=model)
        rows.append(("Linear" if model.startswith("log_") else "Blend" if model=="blend" else "Boost", display(model),
                     average(vals,"ap_risk"),stdev(float(r["ap_risk"]) for r in vals),
                     *(average(vals,k) for k in ("roc_auc","accuracy","f1_risk","fit_ms","score_ms"))))
    p.table(("Family", "Model", "AP ± SD", "ROC AUC", "Acc.", "F1", "Fit ms", "Score ms"),
            [(group,name,f"{a:.4f} ± {sd:.4f}",fmt(roc),fmt(acc) if name!="Rank blend" else "—",fmt(f1) if name!="Rank blend" else "—",
              fmt(fit,0) if name!="Rank blend" else "—",fmt(score,0) if name!="Rank blend" else "—")
             for group,name,a,sd,roc,acc,f1,fit,score in rows],(44,107,77,41,36,35,37,43),
            "Ten locked folds. SD is the sample standard deviation across folds. Accuracy and RISK F1 use 0.5. Fit and score exclude feature construction. The deployed row is in bold.",
            highlight_row=next(i for i,row in enumerate(rows) if row[1]=="Logistic text"))
    p.figure(cv.parent/"study_figures/ap_intervals.png","Mean AP across 30 paired splits and nominal intervals with a dependence correction. Use the paired contrasts for model comparisons.")
    comparison_table(p,[r for r in main if r["family"] in ("matched","weka")],
                     "Main and Weka comparisons. Nadeau–Bengio intervals correct for dependent folds at nominal 95% per contrast. Raw p and family-wise Holm p are shown separately. Weka comparisons use the ten common folds.")


def fixed_vintage_report(p, evidence):
    scores = read_rows(evidence / "metrics.csv")
    cohorts = read_rows(evidence / "cohorts.csv")
    weights = [r for r in read_rows(evidence / "weights.csv") if r["selected"] == "True"]
    comparisons = read_rows(evidence / "intervals.csv")
    origins = (2018, 2020, 2022)
    windows = {2018: "2018–2019", 2020: "2020–2021", 2022: "2022 onward"}

    def find(year, model="log_text", policy="empirical"):
        return by(scores, origin=year, model=model, policy=policy)[0]

    p.sub("5.6 Fixed-vintage evaluation and alert policies")
    p.add("We examined three disjoint decision windows with rolling origins (Tashman, 2000). At each origin, we fitted base, context and text Logistic models with C=0.5 on parents whose review 15 preceded January 1 of the previous year. "
          "Validation parents first became scorable in that previous year and finished the outcome window before the origin. The fitted models scored both validation and test. "
          "This fixed model vintage ties score calibration to the scoring rule that produced the validation scores. The forward-refit analysis in Table 12 used newer fitting cohorts.")
    p.add("The blend assigned a nonnegative weight to the text score and the remaining weight to the base score. We selected the weight from 0, 0.25, 0.5, 0.75 and 1 using validation AP, with ties favoring the lower text weight. "
          "The test windows were used for evaluation. They had appeared in earlier diagnostics, so this remains a retrospective comparison (Cawley &amp; Talbot, 2010).")
    p.table(("Decisions", "Fit n", "Val. n", "Test n", "Text wt.", "Base AP", "Context AP", "Text AP", "Blend AP"),
            [(windows[y], *(f"{int(by(cohorts,origin=y,split=name)[0]['n']):,}" for name in ("fit","validation","test")),
              fmt(by(weights,origin=y)[0]["weight"],2), *(fmt(find(y,model)["ap"],4) for model in ("log_base","log_context","log_text","blend")))
             for y in origins],(66,39,39,42,39,46,51,46,52),"Frozen-vintage ranking by decision window. The text-minus-context contrast isolates the change from adding text. All scores are evaluated on the same products within each row.")
    p.table(("Decisions", "Blend Δ AP", "Nominal 95% interval", "Blend Δ cost", "Nominal 95% interval"),
            [(windows[int(r["origin"])],signed(r["ap_delta"]),f"[{signed(r['ap_low'])}, {signed(r['ap_high'])}]",
              signed(r["cost_delta"],3),f"[{signed(r['cost_low'],3)}, {signed(r['cost_high'],3)}]")
             for r in by(comparisons,candidate="blend",reference="log_text")],(81,70,109,62,98),
            "Blend minus text. Costs use a separately chosen empirical threshold for each model. Intervals resample test months, keeping fitted rules fixed. They omit training uncertainty and are nominal per contrast.")
    p.add("We compared threshold rules on the unchanged held-out scores. The empirical rule minimized three missed-risk units per false-alert unit on validation. "
          "The probability rule used sigmoid calibration learned on validation followed by the expected-cost cutoff 0.25 (Elkan, 2001). "
          "We also replayed the previously fitted threshold and selected the highest 5% by score, breaking ties by parent ID.")
    p.table(("Decisions", "v3 cut", "New cut", "New alerts", "New cost", "Old cost", "Sigmoid cost", "Top-5% cost"),
            [(windows[y],fmt(find(y,policy="v3_fixed")["threshold"],3),fmt(find(y)["threshold"],3),percent(find(y)["alert_share"],1),
              fmt(find(y)["cost"]),fmt(find(y,policy="v3_fixed")["cost"]),fmt(find(y,policy="sigmoid_cost")["cost"]),
              fmt(find(y,policy="top_5")["cost"])) for y in origins],(75,43,43,55,49,47,56,52),
            "Logistic text on the frozen-vintage predictions. All costs are per product at FN:FP = 3:1. New cut and alerts refer to the vintage-specific empirical threshold. Old cost uses the v3 cutoff on these same scores.")
    last = find(2022)
    p.add(f"For 2022 onward, sigmoid calibration changed text Brier from {fmt(last['brier'],4)} to {fmt(last['sigmoid_brier'],4)} "
          f"and log loss from {fmt(last['log_loss'],4)} to {fmt(last['sigmoid_log_loss'],4)}. The score archive contains these metrics for all windows.")
    rises = sum(float(r["ap_low"]) > 0 for r in by(comparisons,candidate="blend",reference="log_text"))
    p.add(f"The blend's AP interval was above zero in {rises} of the three windows. The empirical blend-versus-text cost intervals covered zero. "
          f"For the 2022+ text scorer, the new threshold changed cost from {fmt(find(2022,policy='v3_fixed')['cost'])} to {fmt(last['cost'])} "
          f"and increased the alert share from {percent(find(2022,policy='v3_fixed')['alert_share'],1)} to {percent(last['alert_share'],1)}. "
          "This cost reduction requires capacity for additional reviews.")


def report(code, output, study_v4=False):
    runs=code/"runs"
    cv, audit, wk, transfer = (runs / s for s in ("study_cv","study_v3","study_v3_weka","study_v3_transfer"))
    record=read_json(audit/"manifest.json")
    weka=read_json(wk/"manifest.json")
    chronology=read_json(transfer/"manifest.json")
    profile=read_json(code/"data/prepared/data_profile.json")
    features=read_json(audit/"data_profile.json")
    if (record["repeats"] != 3 or record["folds_sha256"] != weka["folds_sha256"]
            or not record["products_sha256"]==chronology["products_sha256"]==profile["products_sha256"]):
        raise ValueError("Report inputs use inconsistent folds or products")
    meta=read_json(code/"models_text/metadata.json")
    latency=read_json(code/"models_text/latency.json")["log_text"]
    if meta["recommended"] != "log_text":
        raise ValueError("Report expects the selected Logistic text bundle")
    v4_evidence = runs / "study_v4"
    temporal_abstract = ""
    if study_v4:
        from study_v4 import verify_evidence

        verify_evidence(code, v4_evidence)
        last = by(read_rows(v4_evidence/"intervals.csv"),origin=2022,candidate="blend",reference="log_text")[0]
        temporal_abstract = f"In the fixed-vintage 2022+ replay, the validation-selected blend changed AP by {signed(last['ap_delta'],3)} versus text. "
    contrasts=read_rows(audit/"contrasts.csv")
    work=read_rows(cv/"metrics.csv")
    dates=read_rows(transfer/"calendar.csv")
    intervals=read_rows(transfer/"intervals.csv")
    oracle=read_json(cv/"oracle.json")
    ops=read_json(audit/"operation.json")
    policies=read_rows(audit/"logistic_policies.csv")
    budgets=read_rows(cv/"budget.csv")
    five=by(budgets,model="log_text",budget=5)
    costs=by(read_rows(cv/"cost.csv"),model="log_text",ratio=3)
    prevalence=profile["risk_count"]/profile["products_used"]
    model_ap=average(by(work,model="log_text"),"ap_risk")
    first_ap=average(by(work,repeat=1,model="log_text"),"ap_risk")
    j48=average(by(work,repeat=1,model="j48"),"ap_risk")
    oracle_fraction=(first_ap-prevalence)/(oracle["mean_ap"]-prevalence)
    cost=average(by(policies,policy="cost"),"cost")
    blank=average(costs,"none_cost")
    method=effects(contrasts,"cat_text","log_text")
    text_gap=effects(contrasts,"log_text","log_context")
    sequence=effects(contrasts,"cat_text_rich_sequence","cat_text")
    partial=effects(contrasts,"binomial_partial","binomial_base")
    time_results=by(intervals,kind="overlapping",candidate="log_text")
    gains=[float(row["delta_ap"]) for row in time_results]
    source=read_json(code/"data/prepared/source_manifest.json")
    title="Early Warning of Low Ratings in Amazon Appliances"
    p=Paper()
    if study_v4:
        p.styles["reference"].fontSize = 9.5
        p.styles["reference"].leading = 11.5
        p.styles["reference"].spaceAfter = 4
    p.add(small_caps(title,18),"cover")
    p.story.append(Table([[Paragraph(f"<b>{escape(name)}</b><br/>{sid}",p.styles["author"]) for name,sid in MEMBERS]],
                         colWidths=[WIDTH/3]*3,hAlign="LEFT",style=[("LEFTPADDING",(0,0),(-1,-1),0)]))
    p.add("ABSTRACT","abstract_head")
    repo=REPOSITORY_URL.removesuffix(".git")
    p.add(f"We predicted whether at least two of the next five reviews of an Amazon Appliances product would rate it one or two stars. "
          f"Of {profile['products_used']:,} eligible products, {profile['risk_count']:,} were positive. Cross-fitted review text and a regularized Logistic model "
          f"achieved AP {model_ap:.4f} across 30 paired splits. The Weka J48 baseline achieved {j48:.3f} on the ten common folds. "
          f"On matched text inputs, the CatBoost difference was {signed(method['delta_ap'])} (nominal corrected 95% CI {confidence(method)}). "
          f"Logistic text AP changes over the base model ranged from {signed(min(gains),3)} to {signed(max(gains),3)} across five forward cutoffs. "
          f"On ten folds Logistic text achieved AP {first_ap:.3f}, about {percent(oracle_fraction,0)} of the normalized AP of the conditional latent-risk simulation "
          f"(AP {oracle['mean_ap']:.3f}). At 5% review capacity, precision was {percent(average(five,'precision'),1)} and recall was "
          f"{percent(average(five,'recall'),1)}. A 3:1 rule saved {percent(1-cost/blank,0)} versus no alerts. {temporal_abstract}"
          f'The code is available at: <link href="{repo}" color="#173e76"><font size="7.6">{repo}</font></link>.',"abstract")

    p.section("1. Introduction")
    p.add("Early warning directs limited review capacity toward products whose later ratings suggest recurring problems. Data mining extracts patterns from observations. "
          "Supervised machine learning estimates future outcomes from past examples whose outcomes are known. We built and evaluated both components on Amazon Reviews’23 (Hou et al., 2024; McAuley Lab, n.d.).")
    p.add("<b>RQ1.</b> Did boosting improve ranking relative to Logistic on the same inputs? <b>RQ2.</b> Which rating, text and sequence features contributed and transferred across time? "
          "<b>RQ3.</b> How many risky products could a reviewer find under fixed capacity or specified costs?")
    p.figure(audit/"pipeline.png","Review preparation, cross-fitting, classification and alerting. Scoring used observations available through review ten.")

    p.section("2. Data Pre-Processing")
    p.sub("2.1 Raw data overview")
    low,high=profile["clean_timestamp_range_utc"]
    p.add(f"The Appliances JSONL contained ten fields and {profile['raw_rows']:,} rows. Clean timestamps ranged from {low[:10]} to {high[:10]} UTC. "
          "We used rating and timestamp to order the reviews, parent_asin, asin and user_id to group or deduplicate them, and title, text and verified_purchase within the history. "
          "We excluded images and helpful_vote because the latter had no reliable observation timestamp. Catalog prices, vote totals and lifetime rating summaries were excluded.")
    raw_bins=", ".join(f"{k}: {v:,}" for k,v in profile["reviews_per_product_bins"].items())
    p.table(("Check", "Result"),[("Valid reviews after deduplication",f"{profile['clean_reviews']:,}"),("Parents with valid reviews",f"{profile['products_total']:,}"),
            ("Parents by valid-review count",raw_bins),("Labeled parents",f"{profile['normal_count']:,} NORMAL and {profile['risk_count']:,} RISK"),
            ("First-ten verified share",percent(features["verified_share"],1)),("Median title/body length",f"{features['median_title_chars']:.0f} and {features['median_body_chars']:.0f} characters")],
            (168,252),"Cleaning and coverage. The verified and length summaries refer to first-ten reviews of the eligible cohort.")
    p.sub("2.2 Cleaning")
    p.add(f"We validated JSON, identifiers, integer ratings in [1,5], and UTC milliseconds. We removed {profile['duplicates_removed']:,} duplicated events "
          f"with the same parent, timestamp, variant, reviewer and rating. We preserved valid low ratings and long gaps. "
          f"We excluded {profile['products_under_15']:,} parents that had fewer than 15 reviews and {profile['products_tied_timestamp']:,} with ambiguous ordering in the first 15 reviews or at the 15/16 boundary.")
    p.figure(audit/"eda_extended.png","History span by class, elapsed outcome time from review ten to review fifteen, and historical mean stars by class.")
    p.add("The history spans overlapped across classes. Risk products had lower historical ratings, while the outcome delay varied widely. A decision after ten observations thus has a different calendar horizon across products.")
    p.sub("2.3 Transformation and output")
    p.add("The prepared data contained each parent ID, ten ratings and ten timestamps, the future low count, and the label. We kept observed review text and the matching aggregate context in a separate keyed workspace. Raw IDs served as join keys and fold assignments.")
    p.table(("Group","Fields","Columns"),[("Base","Mean, low/middle/high shares, last star and history span",6),
            ("Dispersion/recency","SD, one-star count, last-three/five summaries, slope, streak, time since last low",9),
            ("Gaps","Log span, median/last/min gap and coefficient of variation",5),("Observed context","Variant count/share, reviewer count, verified/known shares and three text length summaries",8),
            ("Text","Five document score columns and five individual-review summaries",10)],(110,256,54),
            "The first four groups form the 28-column numeric context. Text adds ten scores. Additional trial columns were assessed in separate branches.")
    samples=read_products(code/"data/prepared/products.csv.gz")
    examples=[next(row for row in samples if row.label==label) for label in ("NORMAL","RISK")]
    p.table(("Parent","Observed ten ratings","Future low","Class"),[(r.parent_asin," ".join(map(str,r.history.ratings)),r.future_low_count,r.label) for r in examples],
            (97,165,79,79),"Two cleaned product examples. Only the first-ten history was supplied at inference.")
    p.figure(runs/"study_figures/slices_and_correlation.png","Risk by number of low historical ratings and correlation among the six base features.")

    p.section("3. Classification/Prediction Algorithm")
    p.sub("3.1 Weka model selection")
    p.add(f"Weka {weka['environment']['weka']} ran via python-weka-wrapper3 and JPype on Java {weka['environment']['java']} (Hall et al., 2009; Reutemann, 2026; JPype developers, 2026). "
          "We exported J48 as <b>DECISIONTREE.model</b> for inspecting splits and linear SimpleLogistic as <b>WEKA_LOGISTIC.model</b> for ranking. "
          "SimpleLogistic used 30 LogitBoost iterations. We selected from two J48 settings and three Logistic variants using AP over three stratified inner folds. "
          "Fixed Bagging(J48) used 40 resampled pruned trees. Depth-six RandomForest was another fixed outer comparator (University of Waikato, 2026a–c).")
    structure=weka["tree"]
    p.add(f"The exported tree contained {structure['leaves']} leaves and reached depth {structure['depth']}. The first split lines are shown below. "
          "The complete tree is archived as decision_tree.txt.")
    p.code("\n".join(structure["first_rules"][:5]))
    p.sub("3.2 Implementation and ARFF")
    p.add("We emitted six numeric columns and a final nominal NORMAL/RISK class, checked attribute ordering against the fitted header and masked class values while scoring. "
          "We kept JVM diagnostics off the prediction output and checked probabilities after serialization. The example rounds the six numeric inputs to four decimals.")
    keep(p,lambda: p.code(format_arff(runs/"experiment_01/fold_01/train_base.arff")))
    p.sub("3.3 Tree results")
    default=by(read_rows(runs/"revision_weka/summary.csv"),model="j48")[0]
    ties=read_rows(wk/"selection.csv")
    p.add(f"At 0.5, default J48 had accuracy {percent(default['accuracy'],1)}, RISK precision {percent(default['precision_risk'],1)}, and RISK recall {percent(default['recall_risk'],1)}. "
          f"Its test folds had {average(ties,'j48_unique_scores'):.1f} distinct scores on average. The pessimistic and optimistic AP diagnostics under tie reordering averaged "
          f"{average(ties,'j48_tie_pessimistic_ap'):.3f} and {average(ties,'j48_tie_optimistic_ap'):.3f}. These diagnostic orderings use the held-out labels.")

    p.section("4. Improvement of Results")
    p.sub("4.1 Compared models")
    p.add("We fitted ridge Logistic on standardized base, context and context-plus-text columns and compared CatBoost on the same predictors. We selected Logistic C from 0.05, 0.5 and 5 within outer-train (le Cessie &amp; van Houwelingen, 1992). "
          "Fixed CatBoost used 300 trees, depth four and learning rate 0.05 (Pedregosa et al., 2011; Prokhorenkova et al., 2018; CatBoost developers, n.d.). "
          "The prespecified CatBoost rule required a mean AP advantage of at least 0.003 and a positive lower interval bound. "
          "We also averaged within-test normalized ranks and evaluated a nested CatBoost tuning branch.")
    p.add("We encoded word unigrams and bigrams from all review text, low-rated review text, the last three reviews and the titles. The fifth hashed view used character 3–4 grams of the last-three text. "
          "We fitted training-only TF-IDF and document Logistic models and selected their C and minimum frequency inside the fit partition. A review-level SGD Logistic learner used the product target and yielded maximum, mean, top-two mean, recent mean and low-review maximum. "
          "Each parent's ten reviews stayed together during cross-fitting (Weinberger et al., 2009).")
    results(p,cv,wk,contrasts)
    p.sub("4.3 Additional experiments")
    p.add(f"We modeled actual review stars in an auxiliary multinomial naive Bayes learner (McCallum &amp; Nigam, 1998). We hashed capped titles/bodies into 8,192 word-count bins and stratified counts by parent and whether the review had at most two stars. "
          f"The corpus provided {record['review_population']:,} deduplicated reviews before excluding each scored product ({record['background_reviews']:,} from parents outside the labeled cohort). "
          "We cross-fitted by parent, pooled each product's ten observed scores, and added measures of text–rating disagreement including high complaint scores in 4–5-star reviews. The scores reflect predicted review stars. "
          "The lexicon counted distinct reviews mentioning each of durability, failure, leaks, fit and parts.")
    p.add("We removed each of the ten text columns in turn and removed all individual-review columns together. The faster branch kept four word views with fixed C and minimum count. "
          "Pruned numeric inputs used star histograms, dispersion and recency. The interaction branch added low-count bins and multiplied each text score by an indicator for 0–2 historical low reviews. "
          "One inner split selected C and ridge, lasso or elastic net for this branch. A separate sparse Logistic model fitted document TF-IDF jointly with numeric context conditional on the other inputs.")
    p.add("We mined low/middle/high subsequences with PrefixSpan and tested contiguous last-five tokens using star, gap, verified flag and variant change (Pei et al., 2004). The rich-pattern sensitivity added selected match counts after text. "
          "For error analysis, a separate Logistic classifier was fitted only on training parents with 0–2 low historical reviews. Its predictions replaced the general model's scores only in that stratum.")
    p.add("We formed expanding calendar folds from pairs whose fifteenth review preceded the cutoff and tested decisions from the cutoff onward. We also restricted the same predictions to three disjoint time windows. "
          "An entirely pre-2018 validation set defined the frozen cost threshold. In a 2021 sensitivity we used exponential label-date weights with a 730-day half-life, the decision date in UTC days, and optional store/category encoded by smoothed cross-fitted risk rates. "
          "For the family-proxy split, hashed title unigrams and bigrams entered a 36-cluster MiniBatchKMeans fit, and GroupKFold held out whole clusters. Catalog titles were used only to assign these diagnostic groups.")
    p.add("For label sensitivities, we optimized binomial loss with low and non-low counts as sample weights and added 4,109 partly observed training products in one version. "
          "The Dirichlet-smoothed ordinal score used the train rating histogram as prior counts and assigned decreasing losses to each star level. The beta-binomial fit shared a latent risk across the observed and future counts. "
          "We simulated 120 datasets and ranked by the simulated latent risk, assuming conditional independence.")

    variants=read_rows(audit/"variant_metrics.csv")
    exploratory=by(contrasts,family="v3_exploratory")
    p.sub("4.4 Review-signal and complexity results")
    names=("pruned_numeric","pruned","drop_review_group","pruned_four_views","complaints","lexicon","lean_complaints","interactions_fixed","interactions_regularized","joint_numeric_text")
    comparison_table(p,[next(r for r in exploratory if r["candidate"]==name) for name in names],
                     "Exploratory 30-pair changes. Reference is Logistic text except pruned numeric, which uses Logistic context. Intervals are nominal. Holm covers all v3 feature trials.")
    ablation=[r for r in exploratory if r["candidate"].startswith("drop_") and r["candidate"]!="drop_review_group"]
    p.table(("Dropped score","Δ AP","Nominal 95% CI"),[(r["candidate"].removeprefix("drop_").replace("_"," "),signed(r["delta_ap"]),confidence(r)) for r in ablation],
            (193,80,147),"Each column was removed from the full Logistic text design on the same 30 splits. Removing one pooled score still requires fitting its shared review learner.")
    numeric_ablations=read_rows(cv/"feature_ablation.csv")
    p.table(("Numeric block","Added to base AP","Omitted from context AP"),
            [(name.replace("_"," "),fmt(average(by(numeric_ablations,group=name,mode="add_in"),"ap"),4)
              if by(numeric_ablations,group=name,mode="add_in") else "—",
              fmt(average(by(numeric_ablations,group=name,mode="leave_out"),"ap"),4))
             for name in dict.fromkeys(r["group"] for r in numeric_ablations)],(155,127,138),
            "Ten-fold Logistic numeric ablation. Recency motivated the pruned-model design. The full bundle retains the context columns.")
    full_t=average(by(variants,model="log_text"),"seconds")
    lean_t=average(by(variants,model="pruned_four_views"),"seconds")
    lean_gap=effects(exploratory,"pruned_four_views","log_text")
    p.add(f"Observed mean stacking time was {full_t:.1f} s per fold for the full design. Four fixed word views plus the pruned final fit took {lean_t:.1f} s per fold. "
          f"The lower bound of {signed(lean_gap['ci_low'])} AP fell below the prespecified −0.001 tolerance for the speed trade-off. "
          f"The auxiliary learner's AP effect was {signed(effects(exploratory,'complaints','log_text')['delta_ap'])} after full text. "
          "The exploratory regularization search had a finite optimizer budget and some elastic-net fits reached it. These comparisons reuse the research cohort, and the deployment bundle uses the previously validated Logistic design.")
    minilm=runs/"study_v3_minilm/metrics.csv"
    if minilm.is_file():
        frozen=read_rows(minilm)
        mini_pairs=[{k:(v if k=="model" else float(v)) for k,v in row.items()} for row in frozen]
        mini_gap=paired_intervals(mini_pairs,(("context_embedding","context"),))[0]
        p.add(f"A frozen MiniLM encoder pooled masked tokens from the last three observed titles and the latest body, truncated to 48 tokens. "
              f"On ten folds, Logistic reached AP {average(by(frozen,model='context_embedding'),'ap_risk'):.4f} with context and embeddings, "
              f"{average(by(frozen,model='context'),'ap_risk'):.4f} with the matched numeric context and {average(by(frozen,model='embedding_only'),'ap_risk'):.4f} with embeddings alone. "
              f"The paired difference over matched context was {signed(mini_gap['delta_ap'])} with nominal corrected interval {confidence(mini_gap)}. We used the published encoder with its original pretraining corpus (Sentence Transformers, n.d.).")

    p.section("5. Model Evaluation")
    p.sub("5.1 Ranking, capacity, calibration and runtime")
    p.add("AP summarizes the precision–recall curve and is compared with the positive prevalence (Saito &amp; Rehmsmeier, 2015). We ranked held-out parents by score and used parent ID to resolve capacity ties. "
          "The bootstrap resampled products within test folds with the fitted scoring rules fixed. The half policy used threshold 0.5. F2 weighted recall more than precision. "
          "The cost policy minimized 3 × FN + FP on training-only predictions.")
    p.table(("Review budget","Precision", "95% CI", "Recall", "95% CI"),[(f"{k}%",percent(average(by(budgets,model="log_text",budget=k),"precision"),1),
             " to ".join(percent(v,1) for v in ops["budget"][str(k)]["precision"]),percent(average(by(budgets,model="log_text",budget=k),"recall"),1),
             " to ".join(percent(v,1) for v in ops["budget"][str(k)]["recall"])) for k in (1,5,10,20,30)],
             (81,64,96,64,115),"Logistic text on ten test folds. The intervals use 1,000 stratified-by-fold product bootstrap replicates.")
    p.figure(audit/"budget_delta.png","Precision and recall differences against Logistic base for budgets up to 30%. Units are percentage points.")
    policy_names={"half":"Threshold 0.5","f2":"Maximize F2","cost":"Minimize cost"}
    p.table(("Rule at 3:1","Alerts","Precision","Recall","Cost","Cost 95% CI"),
            [(policy_names[name],percent(average(rows,"alert_share"),1),percent(average(rows,"precision"),1),percent(average(rows,"recall"),1),
              fmt(average(rows,"cost"))," to ".join(fmt(v) for v in ops["cost"][name])) for name in policy_names for rows in [by(policies,policy=name)]]+
            [(name,r,"—","—",fmt(average(costs,k)),"—") for name,r,k in (("No alerts","0%","none_cost"),("Alert all","100%","all_cost"),
             ("Random at same budget","Matched","random_cost"))],(123,49,53,48,48,99),"Logistic text. Costs are units per product, with one unit per false alert and three per miss.")
    p.figure(audit/"cost_reliability.png","Cost savings by error-cost ratio and reliability of raw versus sigmoid Logistic text scores.")
    raw,sig=(ops["calibration"][name] for name in ("raw","sigmoid"))
    p.add(f"Raw Logistic text gave Brier {raw['brier']:.4f} and log loss {raw['log_loss']:.4f}. The training-only sigmoid check gave {sig['brier']:.4f} and {sig['log_loss']:.4f}. "
          f"The bundle uses raw scores and stores a 3:1 threshold of {meta['thresholds']['log_text']['cost']:.4f} fitted to full-cohort out-of-fold predictions. "
          f"Warm product scoring took {latency['warm_prediction_median_ms']:.2f} ms median and {latency['warm_prediction_p95_ms']:.2f} ms at the 95th percentile over 40 trials on Windows. "
          f"The v3 workers ran on a Windows Intel Core i7-4790 host. Their execution times summed to {sum(record['repeat_seconds'])/60:.1f} minutes for the three repeats, including sensitivity branches. "
          f"Preparing the auxiliary review counters took {record['review_preparation_seconds']/60:.1f} minutes. Concurrent workers shared the CPU, so these timings describe the measured stages under that load.")
    f2=by(policies,policy="f2")
    p.add(f"Maximizing F2 raised recall to {percent(average(f2,'recall'),1)} while flagging {percent(average(f2,'alert_share'),1)} of products. "
          f"It incurred {average(f2,'cost'):.3f} cost per product under the 3:1 scenario. This illustrates the workload and cost trade-off of optimizing recall.")
    p.figure(audit/"group_effects.png","Conditional odds coefficients of the deployed Logistic bundle and held-out AP drops from shuffling entire rating/text blocks. Coefficient units are per train standard deviation.")
    p.add("Shuffling a block preserved relationships among its columns. Both tests describe model behavior. Correlation and the shared information between ratings and text limit a causal interpretation.")

    p.sub("5.2 Error analysis")
    cuts=read_rows(audit/"logistic_slices.csv")
    keys=("0","1","2","3","4+","0–2")
    p.table(("Historical low", "n", "RISK", "Base AP", "Text AP", "Base P@5%", "Text P@5%", "Text recall 0.5"),
            [(k,f"{sum(int(r['n']) for r in text_rows):,}",sum(int(r["risk"]) for r in text_rows),fmt(average(base,"ap")),fmt(average(text_rows,"ap")),
              percent(average(base,"precision_top5"),1),percent(average(text_rows,"precision_top5"),1),percent(average(text_rows,"recall_half"),1))
             for k in keys for base,text_rows in [(by(cuts,model="log_base",group=k),by(cuts,model="log_text",group=k))]],
            (83,44,38,42,41,54,54,64),"Logistic base versus Logistic text. P@5% is precision at 5% within the slice. AP lift equals AP divided by slice prevalence.")
    zero=by(cuts,model="log_text",group="0–2")
    specialist=read_rows(cv/"slices.csv")
    p.add(f"Within the 0–2 stratum, general Logistic text AP was {average(zero,'ap'):.4f} (lift {average(zero,'lift'):.2f}), and full text with complaint signals gave "
          f"{average(by(cuts,model='complaints',group='0–2'),'ap'):.4f}. The archived specialist sensitivity used a Logistic replacement for CatBoost in this segment and "
          f"found AP {average(by(specialist,model='low_specialist',group='0–2'),'ap'):.4f} versus {average(by(specialist,model='cat_text',group='0–2'),'ap'):.4f} from its general CatBoost comparator. "
          "At threshold 0.5, coverage in this segment was very limited.")

    p.sub("5.3 Temporal robustness")
    ordered=sorted(by(dates,model="log_text"), key=lambda row:(row["kind"]!="overlapping",row["window"]))
    p.table(("Test window","Test n","Base AP","Text AP","Text − base CI","Brier","Fixed alert"),
            [(r["window"],f"{int(r['test']):,}",fmt(by(dates,model="log_base",kind=r["kind"],window=r["window"])[0]["ap_risk"]),fmt(r["ap_risk"]),
              f"[{signed(ci['lower'],3)}, {signed(ci['upper'],3)}]",fmt(r["brier"]),percent(r["frozen_alert_share"],1)) for r in ordered
             for ci in [by(intervals,kind=r["kind"],window=r["window"],candidate="log_text")[0]]],(68,47,55,55,88,49,58),
            "Logistic forward tests. The first five rows test from each cutoff through the corpus end and overlap. The last three decision windows are disjoint. Paired intervals bootstrap test products.")
    group=read_rows(transfer/"clusters.csv")
    g_lo,g_hi=chronology["group_bootstrap_interval"]
    sizes=[n for n in chronology["cluster_sizes"] if n]
    p.add(f"The frozen cost threshold was {chronology['frozen_threshold']:.4f}, estimated before 2018. The time artifacts record log loss, frozen cost, and reliability bins for each window. "
          "The five overlapping intervals included zero. Among the disjoint windows, 2020–2021 showed a positive difference with a nominal interval above zero. "
          f"Title clusters contained {min(sizes):,}–{max(sizes):,} products. Five group folds yielded mean AP {average(by(group,model='log_base'),'ap_risk'):.4f} for base and "
          f"{average(by(group,model='log_text'),'ap_risk'):.4f} for text. The pooled ΔAP was {signed(chronology['group_pooled_delta'])} with a cluster bootstrap interval [{signed(g_lo)}, {signed(g_hi)}]. "
          "Shared titles only approximate a product family.")
    time_options=[r for r in intervals if r["kind"]=="overlapping" and r["window"]=="2021" and r["candidate"] not in ("log_text",)]
    p.add("In the 2021 sensitivity, paired ΔAP over Logistic text was " + ", ".join(
        f"{r['candidate'].removeprefix('log_').replace('_',' ')} {signed(r['delta_ap'])} [{signed(r['lower'])}, {signed(r['upper'])}]" for r in time_options)
        + ". These exploratory intervals are for a single cutoff.")

    p.sub("5.4 Selection bias and scope")
    lifetime=read_json(runs/"revision_diagnostics/cohort_profile.json")
    p.add(f"The labeled cohort covered {percent(profile['products_used']/profile['products_total'],1)} of parents. Median outcome delay was {lifetime['outcome_delay_days_median']:.0f} days "
          f"and its 90th percentile was {lifetime['outcome_delay_days_p90']:.0f} days. Parents with 10–14 reviews had longer median first-ten histories "
          "than those with fully observed labels. We assumed the version of each review in the release represented its historical content. The source lacked historical edit records that would let us estimate the edit rate.")
    if study_v4:
        coverage=read_json(v4_evidence/"coverage.json")
        p.add(f"In the prepared workspaces, {coverage['scorable_in_workspaces']:,} parents had valid first-ten histories recorded for scoring. Of these, "
              f"{coverage['complete']:,} ({percent(coverage['complete']/coverage['scorable_in_workspaces'],1)}) had complete labels. "
              "This workspace denominator combines the locked labeled cohort with valid histories from the 10–14 review group.")
        p.table(("Observed future reviews", "Parents with incomplete window", "Already at least two lows"),
                [(0,f"{coverage['unresolved_without_followup']:,}",0),
                 *((r['observed'],f"{r['parents']:,}",r['at_least_two_low']) for r in coverage['partial_by_exposure'])],
                (124,175,121),"Outcome coverage after review ten. An incomplete window can already meet the RISK rule. Evaluation used complete windows, so these counts are diagnostics for label coverage.")
    external=runs/"study_v3_external"
    if (external/"manifest.json").is_file():
        sensitivity=read_json(external/"manifest.json")
        scores=read_rows(external/"metrics.csv")
        lo,hi=sensitivity["delta_ap_ci"]
        keep(p,lambda: p.add(f"As a category sensitivity, we froze both Appliances models and applied the same eligibility rule to Gift Cards after removing shared parent IDs. "
              f"Among {sensitivity['products']:,} labeled products ({sensitivity['risk']:,} RISK), base and text AP were "
              f"{float(by(scores,model='log_base')[0]['ap_risk']):.4f} and {float(by(scores,model='log_text')[0]['ap_risk']):.4f}. "
              f"The nominal paired product-bootstrap interval for their difference was [{signed(lo)}, {signed(hi)}]. This category sensitivity used a small, different test population."))
    p.sub("5.5 Label and sequence sensitivities")
    p.figure(audit/"oracle.png","AP on ten folds, from historical rating summaries through Logistic text, and a simulated latent-risk reference. The simulation is conditional on its model.")
    p.add(f"On the ten-fold analysis, the five-level ordinal baseline reached AP {average(by(work,repeat=1,model='ordinal_prior'),'ap_risk'):.4f}. The fixed-prior beta-binomial score ranked identically to the historical low share. "
          f"Partial observations changed binomial base AP by {signed(partial['delta_ap'],5)} {confidence(partial)}. After text, richer sequences changed AP by {signed(sequence['delta_ap'])} {confidence(sequence)}. "
          f"The fitted oracle used α={oracle['alpha']:.3f}, β={oracle['beta']:.3f}, and yielded AP {oracle['mean_ap']:.3f} with simulated percentiles {oracle['simulation_interval'][0]:.3f}–{oracle['simulation_interval'][1]:.3f}.")
    comparison_table(p,[r for r in contrasts if r["family"]=="prior_sensitivities"],"Ten-fold sensitivities. Methods and inputs differed across branches, so differences should be interpreted within each contrast.")
    endpoints=read_rows(runs/"revision_cv/alternate_outcomes.csv")
    p.table(("Target", "Products", "Prevalence", "AP", "Normalized AP"),
            [(label,f"{sum(int(r['n_test']) for r in rows):,}",percent(average(rows,"prevalence"),1),fmt(average(rows,"ap")),
              fmt(mean((float(r["ap"])-float(r["prevalence"]))/(1-float(r["prevalence"])) for r in rows)))
             for key,label in (("count_0_to_5","Main outcome, count fit"),("risk_10","Three low in next ten"),
                               ("risk_180","Two low in 180 days")) for rows in [by(endpoints,label=key)]],
            (139,67,72,50,92),"Alternate endpoint sensitivity. All use CatBoost on numeric context. The count is regressed with squared error and ranked against the main binary outcome. Different horizons use distinct cohorts and prevalences.")

    if study_v4:
        fixed_vintage_report(p,v4_evidence)

    p.section("6. Conclusions")
    p.add(f"<b>RQ1.</b> The CatBoost text minus Logistic text effect was {signed(method['delta_ap'])}; the upper interval bound of {float(method['ci_high']):+.4f} fell below the preset 0.003 advantage. "
          "We selected Logistic text. Weka SimpleLogistic provided a competitive numeric reference while the J48 export exposed readable split rules.")
    p.add(f"<b>RQ2.</b> Text added {signed(text_gap['delta_ap'])} AP to Logistic context across 30 paired folds. Sequence and partial-label contrasts were close to zero. "
          "The gain was less stable on later decisions under forward validation. "
          f"The ten-fold model was {oracle['mean_ap']-first_ap:.3f} AP below the simulated latent-risk reference ({percent(oracle_fraction,0)} of its prevalence-adjusted gain). The simulation assumed a stationary product risk and conditionally independent reviews.")
    p.add(f"<b>RQ3.</b> A 5% budget achieved {percent(average(five,'precision'),1)} precision and {percent(average(five,'recall'),1)} recall. The 3:1 cost rule cost {cost:.3f} per product against {blank:.3f} with no alerts. "
          "The cost and F2 policies express different preferences for missed risks and review capacity.")
    if study_v4:
        p.add("The fixed-vintage replay tested a configurable text weight and separate validation thresholds. The historical results support reporting costs and alert capacity alongside AP. "
              "We kept the full Logistic text bundle and provided a deterministic queue with a user-set limit and optional threshold gate. A prospective holdout would be required to promote a new scorer.")
    p.sub("Lessons and limitations")
    p.add("Historical low count concentrated much of the numeric signal. Rating and textual tone overlap, and extracting review text drove the compute cost. "
          "Chronological validation used only outcome windows completed before each cutoff. Choice of a single category, observation of at least 15 reviews, and imperfect title groups constrain transfer. "
          "Future work could test the lightweight candidates prospectively, collect versioned stable catalog attributes, and validate across additional product categories.")

    p.section("7. References")
    references=[(escape(entry),url) for entry,url in (*REFERENCES,*STUDY_REFERENCES) if entry.startswith(("Hall,","Hou,","Holm,","le Cessie,","Nadeau,","Pei,","Prokhorenkova,","Saito,","Weinberger,","Reutemann,","JPype"))]
    references.extend([(PEDREGOSA,"https://www.jmlr.org/papers/v12/pedregosa11a.html"),
                       ("CatBoost developers (n.d.). CatBoostClassifier Python API. Accessed December 5, 2026.","https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier"),
                       (f"McAuley Lab (n.d.). Amazon Reviews’23, Appliances. Source revision {source['revision']}. Accessed December 5, 2026.","https://amazon-reviews-2023.github.io/"),
                       ("McCallum, A., &amp; Nigam, K. (1998). A comparison of event models for naive Bayes text classification. AAAI Workshop.","https://www.cs.cmu.edu/~knigam/papers/multinomial-aaaiws98.pdf"),
                       ("University of Waikato (2026a). J48 API. Accessed December 5, 2026.","https://weka.sourceforge.io/doc.dev/weka/classifiers/trees/J48.html"),
                       ("University of Waikato (2026b). SimpleLogistic API. Accessed December 5, 2026.","https://weka.sourceforge.io/doc.dev/weka/classifiers/functions/SimpleLogistic.html"),
                       ("University of Waikato (2026c). Bagging API. Accessed December 5, 2026.","https://weka.sourceforge.io/doc.dev/weka/classifiers/meta/Bagging.html")])
    if minilm.is_file():
        references.append(("Sentence Transformers (n.d.). all-MiniLM-L6-v2 model card. Accessed December 5, 2026.","https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"))
    if study_v4:
        references.extend((
            ("Cawley, G. C., &amp; Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. JMLR, 11, 2079–2107.","https://jmlr.org/papers/v11/cawley10a.html"),
            ("Elkan, C. (2001). The foundations of cost-sensitive learning. IJCAI, 973–978.","https://ijcai.org/proceedings/2001/133"),
            ("Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy. International Journal of Forecasting, 16(4), 437–450.","https://doi.org/10.1016/S0169-2070(00)00065-0"),
        ))
    for entry,url in sorted(references,key=lambda pair:pair[0].casefold()):
        keep(p,lambda: p.add(f'{entry}<br/><link href="{url}" color="#173e76">{escape(url)}</link>',"reference"))

    if study_v4:
        p.story.append(PageBreak())
    p.section("Appendix A. Commands and inference")
    p.add("Run from code/ with Python 3.11 and JDK 17. Examples use PowerShell. The supplied Unix launcher uses the project environment and remains unverified on Linux.")
    p.code(r'.\.venv\Scripts\python.exe fetch_data.py'+'\n'+r'.\run.cmd prepare --raw data\raw\Appliances.jsonl --out data\rebuilt'+'\n'+
           r'.\run.cmd evaluate --products data\prepared\products.csv.gz --out runs\dev'+'\n'+
           r'.\run.cmd evaluate-split --input-format arff `'+'\n'+
           r'  --train runs\experiment_01\fold_01\train_base.arff `'+'\n'+
           r'  --test runs\experiment_01\fold_01\test_base.arff --out runs\relative'+'\n'+
           r'$fold = (Resolve-Path .\runs\experiment_01\fold_01).Path'+'\n'+
           r'.\run.cmd evaluate-split --input-format arff `'+'\n'+r'  --train (Join-Path $fold "train_base.arff") `'+'\n'+
           r'  --test (Join-Path $fold "test_base.arff") --out runs\holdout'+'\n'+
           r'.\.venv\Scripts\python.exe study_model.py train --out models_text_rebuilt'+'\n'+
           r'.\.venv\Scripts\python.exe study_model.py predict --policy cost'+'\n'+
           r'.\.venv\Scripts\python.exe study_weka.py --bundle runs\study_v3_weka `'+'\n'+
           r'  --model logistic --predict data\demo_history.json')
    p.table(("Input field","Format"),[("parent_asin","A shared product ID across ten records"),("asin, user_id","Nonempty variant and reviewer IDs"),
            ("rating, timestamp","Integer stars 1–5, increasing UTC milliseconds"),("title, text","Optional text"),("verified_purchase","Optional Boolean")],
            (133,287),"Use data/demo_text_history.json for the complete executable input of ten reviews. The example below shows the first two records.")
    demo=read_json(code/"data/demo_text_history.json")
    example=[]
    for row in demo[:2]:
        fields=list(row)
        parts=[json.dumps({k:row[k] for k in fields[a:b]},ensure_ascii=True)[1:-1] for a,b in ((0,3),(3,6),(6,8))]
        example.append("  {"+",\n   ".join(parts)+"}")
    keep(p,lambda: p.code("[\n"+",\n".join(example)+"\n  ...\n]"))
    p.add("Example output from the deployed Logistic text bundle.")
    demo_out=latency["example"]
    if study_v4:
        fields=list(demo_out)
        groups=[json.dumps({k:demo_out[k] for k in fields[i:i+3]},separators=(",", ": "))[1:-1] for i in (0,3)]
        keep(p,lambda: p.code("{" + ",\n ".join(groups) + "}"))
    else:
        keep(p,lambda: p.code(json.dumps(demo_out,indent=2)))
    if study_v4:
        p.sub("A.1 Capacity-limited review queue and replay")
        p.add("In batch.json, place one ten-review array per product inside a top-level array. Each parent must appear once. The queue loads one bundle and orders descending by score, then ascending by parent ID. "
              "The response contains the rank, score and selection flag for each product. The limit bounds selections. Adding cost requires the saved cost threshold as well.")
        keep(p,lambda: p.code(r'.\.venv\Scripts\python.exe study_model.py queue --input batch.json `'+'\n'+
                             r'  --limit 10 --policy cost'+'\n'+
                             r'.\.venv\Scripts\python.exe study_v4.py --verify runs\study_v4'+'\n'+
                             r'.\.venv\Scripts\python.exe study_v3_report.py --study-v4 `'+'\n'+
                             r'  --output report_reproduced.pdf'))
    p.build(output,title)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code",type=Path,default=ROOT)
    parser.add_argument("--output",type=Path,default=ROOT.parent/"report.pdf")
    parser.add_argument("--study-v4",action="store_true",help="include the verified v4 fixed-vintage analysis")
    args=parser.parse_args()
    report(args.code,args.output,args.study_v4)
