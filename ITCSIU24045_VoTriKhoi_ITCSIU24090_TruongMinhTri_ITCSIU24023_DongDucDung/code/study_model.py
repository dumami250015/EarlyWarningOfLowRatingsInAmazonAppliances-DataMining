"""Fit or serve sequence-free review-text risk models."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from time import perf_counter

from catboost import CatBoostClassifier
import joblib
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from config import load_config, utc_ms
from data_io import read_json, sha256_file, staged_output, write_json
from features import base_features
from revision_data import history_features, text_field
from revision_experiment import ROOT, cat, choose_threshold, csv_out, read_rows
from revision_model import encode_input
from study_experiment import cost_threshold, logistic
from study_features import crossfit_text, documents, fit_stack, load_study, stack_predict, text_matrices

FILES = {"cat_text": "CATBOOST_TEXT.cbm", "log_text": "LOGISTIC_TEXT.joblib"}
STACK = "REVIEW_TEXT_STACK.joblib"
ARCHIVED_BUNDLE = ROOT / "models_text"
CALIBRATED_BUNDLE = ROOT / "runs/study_v5/deployment"


def clipped_logit(scores):
    return logit(np.clip(scores, 1e-6, 1 - 1e-6))


def sigmoid_fit(y, raw):
    if len(np.unique(y)) != 2:
        raise ValueError("Sigmoid calibration requires both classes")
    model = LogisticRegression(C=1000).fit(clipped_logit(raw).reshape(-1, 1), y)
    slope = float(model.coef_[0, 0])
    if slope <= 0:
        return 0., float(clipped_logit(y.mean()))
    return slope, float(model.intercept_[0])


def sigmoid_apply(raw, slope, intercept):
    return expit(slope * clipped_logit(raw) + intercept)


def train_bundle(data, cv, config, output):
    provenance = read_json(cv / "manifest.json")
    if not provenance["complete"] or provenance["products_sha256"] != data.manifest["products_sha256"]:
        raise ValueError("A complete evaluation on the fitted cohort is required")
    lookup = {row["model"]: {} for row in read_rows(cv / "predictions.csv") if row["model"] in FILES}
    for row in read_rows(cv / "predictions.csv"):
        if row["model"] in lookup:
            if row["parent_asin"] in lookup[row["model"]]:
                raise ValueError("Duplicate model/product prediction")
            lookup[row["model"]][row["parent_asin"]] = float(row["score"])
    thresholds = {}
    for model, scores in lookup.items():
        if scores.keys() != set(data.ids):
            raise ValueError("Incomplete model/product prediction coverage")
        p = np.array([scores[pid] for pid in data.ids])
        thresholds[model] = {"half": .5, "cost": cost_threshold(data.y, p, 3), "f2": choose_threshold(data.y, p)}
    pair = next(row for row in read_rows(cv / "contrasts.csv") if row["candidate"] == "cat_text" and row["reference"] == "log_text")
    recommended = "cat_text" if float(pair["ci_low"]) > 0 and float(pair["delta_ap"]) >= .003 else "log_text"
    selected_c = Counter(float(row["log_text_c"]) for row in read_rows(cv / "settings.csv") if row["log_text_c"]).most_common(1)[0][0]
    ids = np.arange(len(data.ids))
    with staged_output(output) as stage, threadpool_limits(limits=2):
        oof, _, options = crossfit_text(data, ids, ids, 42)
        stack = fit_stack(data, ids, options)
        matrix = np.column_stack((data.context, oof))
        cat(config, 42).fit(matrix, data.y).save_model(stage / FILES["cat_text"])
        joblib.dump(logistic(selected_c).fit(matrix, data.y), stage / FILES["log_text"], compress=3)
        joblib.dump(stack, stage / STACK, compress=3)
        write_json(stage / "metadata.json", {
            "recommended": recommended, "version": 1, "thresholds": thresholds, "logistic_c": selected_c,
            "text_c": options[0], "text_min_df": options[1], "products_sha256": data.manifest["products_sha256"],
            "checksums": {name: sha256_file(stage / name) for name in (*FILES.values(), STACK)},
            "rule": "CatBoost if paired CI lower > 0 and mean AP gain >= .003; otherwise Logistic",
        })


class Predictor:
    def __init__(self, bundle, model=None):
        self.meta = read_json(bundle / "metadata.json")
        self.model = model or self.meta["recommended"]
        self.sigmoid = self.meta.get("sigmoid")
        if self.model not in self.meta["thresholds"]:
            raise ValueError(f"{self.model} is unavailable in this bundle")
        if self.meta.get("version") == 2:
            if (self.model != "log_text" or self.sigmoid is None or
                    not np.isfinite([self.sigmoid["slope"], self.sigmoid["intercept"]]).all() or
                    self.sigmoid["slope"] < 0):
                raise ValueError("Invalid calibrated bundle metadata")
        model_file = FILES[self.model]
        for name in (model_file, STACK):
            if sha256_file(bundle / name) != self.meta["checksums"][name]:
                raise ValueError(f"Checksum mismatch for {name}")
        # Load these joblib artifacts only from a trusted project build.
        self.stack = joblib.load(bundle / STACK)
        if self.model == "cat_text":
            self.estimator = CatBoostClassifier()
            self.estimator.load_model(bundle / model_file)
        else:
            self.estimator = joblib.load(bundle / model_file)

    def score_raw(self, raw):
        pid, history, context, _ = encode_input(raw)
        records = [(text_field(r, "title")[:300], text_field(r, "text")[:1200]) for r in raw]
        doc, review = documents(records, history.ratings)
        matrices = text_matrices([doc], [review])
        text = stack_predict(self.stack, matrices, np.array([0]), np.array([history.ratings]))
        numeric = np.array([[*base_features(history), *history_features(history), *context]])
        risk = float(self.estimator.predict_proba(np.column_stack((numeric, text)))[:, 1][0])
        return pid, risk

    def score(self, raw):
        pid, risk = self.score_raw(raw)
        if self.sigmoid is not None:
            risk = float(sigmoid_apply(risk, self.sigmoid["slope"], self.sigmoid["intercept"]))
        return pid, risk

    def predict(self, raw, policy):
        pid, risk = self.score(raw)
        threshold = self.meta["thresholds"][self.model][policy]
        return {"parent_asin": pid, "model": self.model, "p_risk": risk, "policy": policy,
                "threshold": threshold, "predicted_label": "RISK" if risk >= threshold else "NORMAL"}

    def queue(self, histories, limit, policy=None):
        if not isinstance(histories, list):
            raise ValueError("Expected a JSON array of ten-review histories")
        if type(limit) is not int or limit < 0:
            raise ValueError("The review limit must be a nonnegative integer")
        threshold = self.meta["thresholds"][self.model][policy] if policy else None
        scored = {}
        for history in histories:
            pid, risk = self.score(history)
            if pid in scored:
                raise ValueError(f"Duplicate parent_asin in review queue: {pid}")
            scored[pid] = risk
        rows = []
        for rank, (pid, risk) in enumerate(sorted(scored.items(), key=lambda item: (-item[1], item[0])), 1):
            eligible = threshold is None or risk >= threshold
            rows.append({"rank": rank, "parent_asin": pid, "p_risk": risk, "selected": rank <= limit and eligible})
        return {"model": self.model, "limit": limit, "policy": policy, "threshold": threshold,
                "scored": len(rows), "selected": sum(row["selected"] for row in rows), "items": rows}


def default_bundle(model=None):
    if model != "cat_text" and (CALIBRATED_BUNDLE / "metadata.json").is_file():
        return CALIBRATED_BUNDLE
    return ARCHIVED_BUNDLE


def recalibrate(bundle, rows, since, as_of, output):
    predictor = Predictor(bundle)
    meta = predictor.meta
    if meta.get("version") != 2 or since < meta["fit_t15_before_ms"] or as_of <= since:
        raise ValueError("Use a calibrated release and a later calibration interval")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON array of labeled calibration histories")
    scored = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"history", "t15_ms", "label"}:
            raise ValueError("Expected history, t15_ms and label in each calibration record")
        pid, raw = predictor.score_raw(row["history"])
        t10 = row["history"][-1]["timestamp"]
        t15, label = row["t15_ms"], row["label"]
        if pid in seen or type(t15) is not int or not since <= t10 < t15 <= as_of or label not in ("NORMAL", "RISK"):
            raise ValueError(f"Invalid or duplicate mature calibration example: {pid}")
        seen.add(pid)
        scored.append({"parent_asin": pid, "t10_ms": t10, "t15_ms": t15, "label": label, "raw": raw})
    scored.sort(key=lambda row: row["parent_asin"])
    y = np.array([int(row["label"] == "RISK") for row in scored])
    raw = np.array([row["raw"] for row in scored])
    slope, intercept = sigmoid_fit(y, raw)
    p = sigmoid_apply(raw, slope, intercept)
    for row, probability in zip(scored, p, strict=True):
        row["sigmoid"] = float(probability)
    with staged_output(output) as stage:
        for name in (FILES["log_text"], STACK):
            shutil.copy2(bundle / name, stage / name)
            if sha256_file(stage / name) != meta["checksums"][name]:
                raise ValueError(f"Copied calibration bundle binary changed: {name}")
        csv_out(stage / "calibration_scores.csv", scored)
        meta.pop("validation_cohort", None)
        meta.update({"sigmoid": {"slope": slope, "intercept": intercept}, "validation_n": len(scored),
                     "as_of_ms": as_of, "calibration_since_ms": since,
                     "calibration_scores_sha256": sha256_file(stage / "calibration_scores.csv"),
                     "source_metadata_sha256": sha256_file(bundle / "metadata.json")})
        meta["thresholds"]["log_text"]["f2"] = choose_threshold(y, p)
        write_json(stage / "metadata.json", meta)


def benchmark(bundle, raw, output):
    rows = {}
    models = read_json(bundle / "metadata.json")["thresholds"]
    for model in models:
        start = perf_counter()
        predictor = Predictor(bundle, model)
        load_ms = (perf_counter() - start) * 1000
        with threadpool_limits(limits=2):
            for _ in range(5):
                expected = predictor.predict(raw, "cost")
            durations = []
            for _ in range(40):
                start = perf_counter()
                result = predictor.predict(raw, "cost")
                durations.append((perf_counter() - start) * 1000)
                assert result == expected
        rows[model] = {"bundle_load_ms": load_ms, "warm_prediction_median_ms": float(np.median(durations)),
                       "warm_prediction_p95_ms": float(np.quantile(durations, .95)), "warmup": 5, "trials": 40,
                       "example": expected}
    write_json(output, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    fit.add_argument("--revision", type=Path, default=ROOT / "data/revision_workspace")
    fit.add_argument("--workspace", type=Path, default=ROOT / "data/study_workspace")
    fit.add_argument("--config", type=Path, default=ROOT / "config.appliances.json")
    fit.add_argument("--cv", type=Path, default=ROOT / "runs/study_cv")
    fit.add_argument("--out", type=Path, required=True)
    predict = commands.add_parser("predict")
    queue = commands.add_parser("queue", help="rank products subject to an optional score gate and a review limit")
    timing = commands.add_parser("benchmark")
    recalibration = commands.add_parser("recalibrate", help="update sigmoid from completed later labels")
    recalibration.add_argument("--bundle", type=Path, default=CALIBRATED_BUNDLE)
    recalibration.add_argument("--input", type=Path, required=True)
    recalibration.add_argument("--out", type=Path, required=True)
    recalibration.add_argument("--since", required=True, help="ISO UTC start for review ten")
    recalibration.add_argument("--as-of", required=True, help="ISO UTC deadline for review fifteen")
    for parser in (predict, queue):
        parser.add_argument("--bundle", type=Path, help="override the released model location")
    timing.add_argument("--bundle", type=Path, default=ARCHIVED_BUNDLE)
    for parser in (predict, timing):
        parser.add_argument("--input", type=Path, default=ROOT / "data/demo_text_history.json")
    queue.add_argument("--input", type=Path, required=True)
    queue.add_argument("--limit", type=int, required=True)
    queue.add_argument("--model", choices=tuple(FILES))
    queue.add_argument("--policy", choices=("cost", "f2", "half"))
    predict.add_argument("--model", choices=tuple(FILES))
    predict.add_argument("--policy", choices=("cost", "f2", "half"), default="cost")
    timing.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "train":
        train_bundle(load_study(args.prepared, args.revision, args.workspace), args.cv, load_config(args.config), args.out.resolve())
    elif args.command == "recalibrate":
        try:
            with threadpool_limits(limits=2):
                recalibrate(args.bundle, read_json(args.input), utc_ms(args.since), utc_ms(args.as_of), args.out.resolve())
        except ValueError as error:
            cli.error(str(error))
    elif args.command == "benchmark":
        benchmark(args.bundle, read_json(args.input), args.out)
    elif args.command == "queue":
        try:
            result = Predictor(args.bundle or default_bundle(args.model), args.model).queue(
                read_json(args.input), args.limit, args.policy)
        except ValueError as error:
            cli.error(str(error))
        print(json.dumps(result, allow_nan=False))
    else:
        try:
            result = Predictor(args.bundle or default_bundle(args.model), args.model).predict(
                read_json(args.input), args.policy)
        except ValueError as error:
            cli.error(str(error))
        print(json.dumps(result, allow_nan=False))
