"""Train and score the revised CatBoost model using ten raw historical reviews."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from catboost import CatBoostClassifier
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from config import load_config, utc_ms
from data_io import read_json, sha256_file, staged_output, validate_history, write_json
from features import base_features
from preparation import normalize_review
from revision_data import history_context, history_features, text_field
from revision_experiment import ROOT, cat, choose_threshold, load_data, logit_input, read_rows
from revision_features import fit_text, occurrences, stacked_text, text_counts, timed_sequence

MODEL = "CATBOOST_TEXT_SEQUENCE.cbm"
LEGACY_MODEL = "CATBOOST_REVISED.cbm"
TEXT = "REVIEW_TFIDF_LOGISTIC.joblib"


def train(products, workspace, run, config, out):
    info = read_json(run / "run_info.json")
    if not info["complete"]:
        raise ValueError("Training the revised bundle requires a complete outer evaluation")
    data = load_data(products, workspace)
    indices = np.arange(len(data.ids))
    sequence, _, patterns = data.sequences.fit_transform(indices, indices, data.y)
    oof_text, _ = stacked_text(data.text, data.y, indices, indices, 42)
    transformer, text = fit_text(data.text, data.y)
    rows = {row["parent_asin"]: row for row in read_rows(run / "predictions.csv") if row["model"] == "cat_full"}
    if rows.keys() != set(data.ids) or any(int(rows[pid]["y"]) != y for pid, y in zip(data.ids, data.y, strict=True)):
        raise ValueError("Calibration predictions do not match the fitted products")
    oof = np.array([float(rows[pid]["score"]) for pid in data.ids])
    calibration = LogisticRegression(C=100, random_state=42).fit(logit_input(oof), data.y)
    calibrated_oof = calibration.predict_proba(logit_input(oof))[:, 1]
    estimator = cat(config, 42).fit(np.column_stack((data.context, sequence, oof_text)), data.y)
    with staged_output(out) as stage:
        estimator.save_model(stage / MODEL)
        joblib.dump((transformer, text), stage / TEXT, compress=3)
        metadata = {
            "version": 1, "files": {name: sha256_file(stage / name) for name in (MODEL, TEXT)},
            "patterns": patterns, "products_sha256": sha256_file(products),
            "thresholds": {"half": .5, "f2": choose_threshold(data.y, calibrated_oof),
                           "cost": choose_threshold(data.y, calibrated_oof, cost=True)},
            "calibration": {"coef": float(calibration.coef_[0, 0]), "intercept": float(calibration.intercept_[0])},
        }
        write_json(stage / "metadata.json", metadata)


def encode_input(reviews):
    if not isinstance(reviews, list) or len(reviews) != 10 or any(not isinstance(row, dict) for row in reviews):
        raise ValueError("Expected exactly ten review objects in chronological order")
    lower = utc_ms("1996-01-01T00:00:00Z")
    upper = utc_ms("2100-01-01T00:00:00Z")
    events, payload = [], []
    for raw in reviews:
        event, reason = normalize_review(raw, "timestamp", 1, lower, upper)
        if reason:
            raise ValueError(f"Invalid review: {reason}")
        events.append(event)
        payload.append((raw.get("verified_purchase"), text_field(raw, "title"), text_field(raw, "text")))
    if len({row[0] for row in events}) != 1:
        raise ValueError("Expected reviews belonging to one parent product")
    history = validate_history([row[4] for row in events], [row[1] for row in events])
    context, document = history_context([row[1:] for row in events], payload)
    return events[0][0], history, context, document


def predict(bundle, reviews, policy):
    pid, history, context, doc = encode_input(reviews)
    meta = read_json(bundle / "metadata.json")
    model_file = MODEL if MODEL in meta["files"] else LEGACY_MODEL
    for name in (model_file, TEXT):
        if sha256_file(bundle / name) != meta["files"][name]:
            raise ValueError(f"Checksum mismatch: {name}")
    # joblib files should be loaded only from trusted project builds.
    transformer, text = joblib.load(bundle / TEXT)
    score = text.predict_proba(transformer.transform(text_counts([doc])))[0, 1]
    matched = occurrences(timed_sequence(SimpleNamespace(history=history)))
    endpoints = [matched.get(tuple(row["pattern"].split()), []) for row in meta["patterns"]]
    vector = (*base_features(history), *history_features(history), *context, *(len(x) for x in endpoints),
              *(x[-1] if x else 0 for x in endpoints), score)
    model = CatBoostClassifier()
    model.load_model(bundle / model_file)
    raw = model.predict_proba(np.array([vector]))[:, 1]
    calibration = meta["calibration"]
    from scipy.special import expit
    calibrated = float(expit(logit_input(raw)[0, 0] * calibration["coef"] + calibration["intercept"]))
    threshold = meta["thresholds"][policy]
    return {"parent_asin": pid, "model": "cat_full", "raw_score": float(raw[0]), "p_risk": calibrated,
            "policy": policy, "threshold": threshold, "predicted_label": "RISK" if calibrated >= threshold else "NORMAL"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fitting = commands.add_parser("train")
    fitting.add_argument("--products", type=Path, default=ROOT / "data/prepared/products.csv.gz")
    fitting.add_argument("--workspace", type=Path, default=ROOT / "data/revision_workspace")
    fitting.add_argument("--run", type=Path, default=ROOT / "runs/revision_cv")
    fitting.add_argument("--config", type=Path, default=ROOT / "config.appliances.json")
    fitting.add_argument("--out", type=Path, required=True)
    scoring = commands.add_parser("predict")
    scoring.add_argument("--bundle", type=Path, required=True)
    scoring.add_argument("--input", type=Path, required=True)
    scoring.add_argument("--policy", choices=("half", "f2", "cost"), default="f2")
    args = parser.parse_args()
    if args.command == "train":
        train(args.products, args.workspace, args.run, load_config(args.config), args.out.resolve())
    else:
        print(json.dumps(predict(args.bundle, read_json(args.input), args.policy), allow_nan=False))
