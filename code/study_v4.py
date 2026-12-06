"""Evaluate scoring and alert policies with one frozen model vintage per test window."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from threadpoolctl import threadpool_limits

from config import utc_ms
from data_io import read_json, read_products, sha256_file, staged_output, write_json
from revision_experiment import ROOT, csv_out, read_rows
from study_experiment import alert_row, cost_threshold, matrices
from study_features import load_study
from study_v3 import logits, probability

WINDOWS = ((2018, 2020), (2020, 2022), (2022, None))
WEIGHTS = (0., .25, .5, .75, 1.)
MODELS = ("log_base", "log_context", "log_text", "blend")
COMPARISONS = (("blend", "log_text"), ("blend", "log_base"), ("log_text", "log_context"))
SEED, DRAWS, RATIO = 42, 1000, 3
EVIDENCE = ("cohorts.csv", "weights.csv", "metrics.csv", "predictions.csv", "intervals.csv", "coverage.json")
INPUTS = ("data/prepared/products.csv.gz", "data/prepared/product_dates.csv", "data/prepared/data_profile.json",
          "data/prepared/source_manifest.json", "runs/study_v3_transfer/manifest.json", "runs/experiment_01/folds.csv")
WORKSPACES = ("data/revision_workspace/profile.json", "data/revision_workspace/history_context.csv",
              "data/revision_workspace/outcomes.csv", "data/revision_workspace/unlabeled.csv",
              "data/study_workspace/manifest.json", "data/study_workspace/reviews.jsonl.gz",
              "data/study_workspace/partial_outcomes.csv")


def january(year):
    return utc_ms(f"{year}-01-01T00:00:00Z")


def partition(decision, outcome, origin, stop):
    validation_start, test_start = january(origin - 1), january(origin)
    test = decision >= test_start
    if stop is not None:
        test &= decision < january(stop)
    return tuple(np.flatnonzero(mask) for mask in (
        outcome < validation_start,
        (decision >= validation_start) & (outcome < test_start),
        test,
    ))


def combine(base, text, weight):
    return (1 - weight) * base + weight * text


def choose_weight(y, base, text):
    scores = [float(average_precision_score(y, combine(base, text, w))) for w in WEIGHTS]
    return WEIGHTS[int(np.argmax(scores))], scores


def calibration(y, validation, test):
    model = LogisticRegression(C=1000).fit(logits(validation), y)
    slope = float(model.coef_[0, 0])
    if slope <= 0:
        return np.full(len(test), y.mean()), 0., float(logits(np.array([y.mean()]))[0, 0])
    return model.predict_proba(logits(test))[:, 1], slope, float(model.intercept_[0])


def top_budget(score, ids):
    alerts = np.zeros(len(ids), dtype=bool)
    alerts[np.lexsort((ids, -score))[:(len(ids) + 19)//20]] = True
    return alerts


def points(y, raw, calibrated):
    return {"ap": average_precision_score(y, raw), "brier": brier_score_loss(y, raw), "log_loss": log_loss(y, raw),
            "sigmoid_brier": brier_score_loss(y, calibrated), "sigmoid_log_loss": log_loss(y, calibrated)}


def month_of(stamp):
    return datetime.fromtimestamp(int(stamp)/1000, tz=timezone.utc).strftime("%Y-%m")


def cohort_record(origin, name, ids, y, decision, outcome, indices):
    return {"origin": origin, "split": name, "n": len(indices), "risk": int(y[indices].sum()),
            "t10_first": int(decision[indices].min()), "t10_last": int(decision[indices].max()),
            "t15_last": int(outcome[indices].max()),
            "parents_sha256": sha256("\n".join(ids[indices]).encode("utf-8")).hexdigest()}


def block_intervals(origin, y, scores, alerts, months):
    groups = [np.flatnonzero(months == month) for month in np.unique(months)]
    generator = np.random.default_rng(SEED)
    values = {pair: [] for pair in COMPARISONS}
    losses = {name: np.where(y, RATIO * ~flags, flags) for name, flags in alerts.items()}
    for blocks in generator.integers(len(groups), size=(DRAWS, len(groups))):
        draw = np.concatenate([groups[i] for i in blocks])
        yy = y[draw]
        if not yy.any() or yy.all():
            continue
        ap = {name: average_precision_score(yy, scores[name][draw]) for name in MODELS}
        cost = {name: losses[name][draw].mean() for name in MODELS}
        for candidate, reference in COMPARISONS:
            values[candidate, reference].append((ap[candidate]-ap[reference], cost[candidate]-cost[reference]))
    for (candidate, reference), sample in values.items():
        if len(sample) < DRAWS//2:
            raise ValueError(f"Insufficient two-class block draws in {origin}")
        low, high = np.quantile(sample, (.025, .975), axis=0)
        yield {"origin": origin, "candidate": candidate, "reference": reference, "months": len(groups),
               "draws": len(sample), "ap_delta": average_precision_score(y, scores[candidate])-average_precision_score(y, scores[reference]),
               "ap_low": low[0], "ap_high": high[0], "cost_delta": (losses[candidate]-losses[reference]).mean(),
               "cost_low": low[1], "cost_high": high[1]}


def coverage(code, data):
    profile = read_json(code / "data/prepared/data_profile.json")
    unresolved = read_rows(code / "data/revision_workspace/unlabeled.csv")
    partial = read_rows(code / "data/study_workspace/partial_outcomes.csv")
    observed = []
    for exposure in range(1, 5):
        group = [r for r in partial if int(r["observed"]) == exposure]
        observed.append({"observed": exposure, "parents": len(group), "at_least_two_low": sum(int(r["low"]) >= 2 for r in group)})
    return {"parent_total": profile["products_total"], "scorable_in_workspaces": len(data.ids) + len(unresolved),
            "complete": len(data.ids), "risk_complete": int(data.y.sum()), "unresolved": len(unresolved),
            "unresolved_with_followup": len(partial), "unresolved_without_followup": len(unresolved)-len(partial),
            "partial_by_exposure": observed}


def run(code, data, stage):
    began = perf_counter()
    previous = read_json(code / "runs/study_v3_transfer/manifest.json")
    if previous["products_sha256"] != data.manifest["products_sha256"]:
        raise ValueError("Previous threshold came from a different product cohort")
    v3_threshold = float(previous["frozen_threshold"])
    decision = np.array([int(row["t10_ms"]) for row in data.outcomes])
    outcome = np.array([int(row["t15_ms"]) for row in data.outcomes])
    public_dates = read_rows(code / "data/prepared/product_dates.csv")
    if any(any(row[key] != dates[key] for key in ("parent_asin", "t10_ms", "t15_ms"))
           for dates,row in zip(public_dates,data.outcomes,strict=True)):
        raise ValueError("Outcome dates disagree with the published cohort dates")
    cohorts, weights, metrics, predictions, intervals = ([] for _ in range(5))
    seen_test = set()
    for origin, stop in WINDOWS:
        fit, valid, test = partition(decision, outcome, origin, stop)
        if any(np.unique(data.y[idx]).size != 2 for idx in (fit, valid, test)):
            raise ValueError(f"Both classes are required in fit, validation and test for {origin}")
        if seen_test.intersection(test):
            raise ValueError("Overlapping forecast test windows")
        seen_test.update(test)
        for name, indices in (("fit",fit),("validation",valid),("test",test)):
            cohorts.append(cohort_record(origin,name,data.ids,data.y,decision,outcome,indices))
        maps, _, _, _ = matrices(data, fit, np.r_[valid,test], SEED)
        scores = {f"log_{name}": probability(data.y[fit], *maps[name]) for name in ("base","context","text")}
        val_y = data.y[valid]
        val_score = {name: p[:len(valid)] for name,p in scores.items()}
        weight, curve = choose_weight(val_y, val_score["log_base"], val_score["log_text"])
        weights.extend({"origin":origin,"weight":w,"validation_ap":value,"selected":w==weight}
                       for w,value in zip(WEIGHTS,curve,strict=True))
        scores["blend"] = combine(scores["log_base"],scores["log_text"],weight)
        y, ids = data.y[test], data.ids[test]
        months = np.asarray([month_of(t) for t in decision[test]])
        held, learned = {}, {}
        for name, score in scores.items():
            validation, p = np.split(score,[len(valid)])
            held[name] = p
            cutoff = cost_threshold(val_y,validation,RATIO)
            calibrated,slope,intercept = calibration(val_y,validation,p)
            learned[name] = p >= cutoff
            policy = [("empirical",cutoff,learned[name]), ("sigmoid_cost",1/(1+RATIO),calibrated >= 1/(1+RATIO)),
                      ("top_5", "", top_budget(p,ids))]
            if name == "log_text":
                policy.extend((("v3_fixed",v3_threshold,p >= v3_threshold),("no_alerts","",np.zeros(len(ids),dtype=bool))))
            scoreset = points(y,p,calibrated)
            for method, threshold, flags in policy:
                metrics.append({"origin":origin,"model":name,"policy":method,"n":len(y),"risk":int(y.sum()),
                                "threshold":threshold,"sigmoid_slope":slope,"sigmoid_intercept":intercept,
                                **scoreset, **alert_row(y,flags,RATIO),"alerts":int(flags.sum())})
            for j, pid in enumerate(ids):
                predictions.append({"origin":origin,"parent_asin":pid,"model":name,"month":months[j],"label":int(y[j]),
                                    "score":float(p[j]),"sigmoid":float(calibrated[j]),"alert_empirical":int(learned[name][j])})
        intervals.extend(block_intervals(origin,y,held,learned,months))
        print(f"{origin}: {len(fit):,} fit, {len(valid):,} validation, {len(test):,} test, text weight {weight:g}",flush=True)
    for filename, rows in (("cohorts.csv",cohorts),("weights.csv",weights),("metrics.csv",metrics),
                           ("predictions.csv",predictions),("intervals.csv",intervals)):
        csv_out(stage/filename,rows)
    write_json(stage/"coverage.json",coverage(code,data))
    write_json(stage/"manifest.json",{"schema":1,"origin_windows":WINDOWS,"weight_grid":WEIGHTS,
               "seed":SEED,"bootstrap_draws":DRAWS,"v3_text_threshold":v3_threshold,"cost_ratio":RATIO,
               "inputs":{name:sha256_file(code/name) for name in INPUTS},
               "fit_workspaces":{name:sha256_file(code/name) for name in WORKSPACES},
               "files":{name:sha256_file(stage/name) for name in EVIDENCE},"seconds":perf_counter()-began})


def require_hashes(root, actual, required):
    if set(actual) != set(required):
        raise ValueError(f"Incomplete file inventory in {root}")
    for name in required:
        if sha256_file(root/name) != actual[name]:
            raise ValueError(f"Checksum mismatch: {root/name}")


def verify_evidence(code, evidence):
    manifest = read_json(evidence/"manifest.json")
    if manifest["schema"] != 1 or manifest["origin_windows"] != [list(w) for w in WINDOWS]:
        raise ValueError("Unsupported v4 study manifest")
    require_hashes(code,manifest["inputs"],INPUTS)
    require_hashes(evidence,manifest["files"],EVIDENCE)
    samples = read_products(code/"data/prepared/products.csv.gz")
    ids = np.asarray([s.parent_asin for s in samples])
    y = np.array([s.label=="RISK" for s in samples],dtype=int)
    dates = read_rows(code/"data/prepared/product_dates.csv")
    if ids.tolist() != [r["parent_asin"] for r in dates]:
        raise ValueError("Published product dates have a different ordering")
    decision,outcome = (np.array([int(r[name]) for r in dates]) for name in ("t10_ms","t15_ms"))
    partitions = read_rows(evidence/"cohorts.csv")
    saved = read_rows(evidence/"predictions.csv")
    recorded = read_rows(evidence/"metrics.csv")
    selections = read_rows(evidence/"weights.csv")
    sizes = 0
    if len(partitions) != len(WINDOWS)*3:
        raise ValueError("Unexpected chronology audit rows")
    if len(selections) != len(WINDOWS)*len(WEIGHTS):
        raise ValueError("Unexpected validation weight rows")
    for origin,stop in WINDOWS:
        splits = partition(decision,outcome,origin,stop)
        for name,index in zip(("fit","validation","test"),splits,strict=True):
            expected = cohort_record(origin,name,ids,y,decision,outcome,index)
            if {k:str(v) for k,v in expected.items()} not in partitions:
                raise ValueError(f"Invalid cohort {origin}/{name}")
        test = splits[2]
        sizes += len(test)
        weight_rows = [r for r in selections if r["origin"] == str(origin)]
        if (tuple(float(r["weight"]) for r in weight_rows) != WEIGHTS
                or any(not 0 <= float(r["validation_ap"]) <= 1 for r in weight_rows)):
            raise ValueError(f"Unexpected validation weight grid for {origin}")
        winner = max(weight_rows, key=lambda r: float(r["validation_ap"]))
        if [r for r in weight_rows if r["selected"] == "True"] != [winner]:
            raise ValueError(f"Invalid validation-based weight selection for {origin}")
        raw_predictions = {}
        for name in MODELS:
            group = [r for r in saved if r["origin"]==str(origin) and r["model"]==name]
            if [r["parent_asin"] for r in group]!=ids[test].tolist() or [int(r["label"]) for r in group]!=y[test].tolist():
                raise ValueError(f"Predictions do not match cohort {origin}/{name}")
            if [r["month"] for r in group] != [month_of(t) for t in decision[test]]:
                raise ValueError(f"Prediction months do not match cohort {origin}/{name}")
            raw,sigmoid = (np.array([float(r[k]) for r in group]) for k in ("score","sigmoid"))
            raw_predictions[name] = raw
            measured = points(y[test],raw,sigmoid)
            model_rows = [r for r in recorded if r["origin"]==str(origin) and r["model"]==name]
            expected_methods = {"empirical","sigmoid_cost","top_5"} | ({"v3_fixed","no_alerts"} if name=="log_text" else set())
            if len(model_rows)!=len(expected_methods) or {r["policy"] for r in model_rows}!=expected_methods:
                raise ValueError(f"Missing operating policies for {origin}/{name}")
            for row in model_rows:
                method = row["policy"]
                if method == "top_5":
                    flags = top_budget(raw,ids[test])
                elif method == "no_alerts":
                    flags = np.zeros(len(test),dtype=bool)
                else:
                    flags = (sigmoid if method=="sigmoid_cost" else raw) >= float(row["threshold"])
                if method=="empirical" and flags.astype(int).tolist()!=[int(r["alert_empirical"]) for r in group]:
                    raise ValueError(f"Empirical alert flags differ for {origin}/{name}")
                for key,value in {**measured,**alert_row(y[test],flags,RATIO),"alerts":int(flags.sum())}.items():
                    np.testing.assert_allclose(float(row[key]),value,atol=1e-10)
        np.testing.assert_allclose(raw_predictions["blend"],
                                   combine(raw_predictions["log_base"], raw_predictions["log_text"], float(winner["weight"])),
                                   atol=1e-10, rtol=0)
    if len(saved) != sizes * len(MODELS) or len(recorded) != len(WINDOWS) * (3*len(MODELS)+2):
        raise ValueError("Unexpected prediction or metric rows")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--verify", type=Path)
    options = parser.parse_args()
    if options.verify:
        verify_evidence(ROOT, options.verify.resolve())
        print("Verified v4 checksums, cohorts and operating metrics.")
    else:
        with staged_output(options.out.resolve()) as stage, threadpool_limits(limits=2):
            study = load_study(ROOT/"data/prepared",ROOT/"data/revision_workspace",ROOT/"data/study_workspace")
            run(ROOT,study,stage)
            verify_evidence(ROOT,stage)
