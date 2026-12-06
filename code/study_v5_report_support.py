"""Collect report evidence from the pinned JSONL and existing Weka folds."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score, f1_score

from config import load_config
from data_io import read_json, sha256_file, staged_output, write_json
from models import read_arff, runtime, score_risk
from revision_experiment import ROOT, csv_out, read_rows
from study_v4 import require_hashes
from study_weka import SPEC, OUTER_CANDIDATES, fit

RUN_NAME = "study_v5_report_evidence"
ARTIFACTS = ("raw_fields.json", "weka_folds.csv")
PUBLIC_INPUTS = (
    "data/prepared/data_profile.json", "data/prepared/source_manifest.json",
    "runs/study_v3_weka/metrics.csv", "runs/study_v3_weka/selection.csv",
    "runs/study_v5_replay/intermediate_tree.csv",
)


def audit_raw(raw, expected):
    if sha256_file(raw) != expected["raw_sha256"]:
        raise ValueError("Raw review source does not match the pinned dataset")
    field_occurrences, optional = Counter(), Counter()
    stars = Counter()
    rows = 0
    with raw.open("rb") as stream:
        for line in stream:
            rows += 1
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
            field_occurrences.update(record.keys())
            for key in ("title", "text"):
                value = record.get(key)
                if not isinstance(value, str):
                    optional[f"{key}_missing"] += 1
                elif not value.strip():
                    optional[f"{key}_blank"] += 1
            flag = record.get("verified_purchase")
            optional["verified_yes" if flag is True else "verified_no" if flag is False else "verified_unknown"] += 1
            value = record.get("rating")
            if type(value) in (int, float) and value in (1, 2, 3, 4, 5):
                stars[str(int(value))] += 1
    if rows != expected["raw_rows"]:
        raise ValueError("Raw review count differs from preparation evidence")
    return {"raw_rows": rows, "raw_sha256": expected["raw_sha256"], "field_occurrences": dict(sorted(field_occurrences.items())),
            "missing_and_blank": {f"{key}_{reason}": optional[f"{key}_{reason}"]
                                  for key in ("title", "text") for reason in ("missing", "blank")},
            "verification": {status: optional[f"verified_{status}"] for status in ("yes", "no", "unknown")},
            "stars": dict(sorted(stars.items()))}


def weka_scores(code):
    from weka.classifiers import Classifier

    ref = code / "runs/experiment_01"
    saved = code / "runs/study_v3_weka"
    selected = {int(row["fold"]): row for row in read_rows(saved / "selection.csv")}
    expected = {(int(row["fold"]), row["model"]): row for row in read_rows(saved / "metrics.csv")}
    expected.update({(int(row["fold"]), "intermediate_j48"): row
                     for row in read_rows(code / "runs/study_v5_replay/intermediate_tree.csv")})
    config = load_config(code / "config.appliances.json")

    def check(fold, name, y, scores):
        alerts = scores >= .5
        row = {"fold": fold, "model": name, "accuracy": float((y == alerts).mean()),
               "precision_risk": precision_score(y, alerts, zero_division=0),
               "recall_risk": recall_score(y, alerts, zero_division=0),
               "f1_risk": f1_score(y, alerts, zero_division=0),
               "ap_risk": average_precision_score(y, scores), "roc_auc": roc_auc_score(y, scores)}
        old = expected[fold, name]
        for new_key, old_key in (("accuracy", "accuracy"), ("ap_risk", "ap"), ("f1_risk", "f1_risk"), ("roc_auc", "roc_auc")):
            if old_key in old:
                np.testing.assert_allclose(row[new_key], float(old[old_key]), rtol=0, atol=1e-10,
                                           err_msg=f"Archived Weka fold {fold}: {name}, {old_key}")
        return {**row, "fit_ms": old["fit_ms"], "score_ms": old["score_ms"]}

    with runtime([SPEC], config):
        for fold in range(1, 11):
            part = ref / f"fold_{fold:02}"
            train, _ = read_arff(part / "train_base.arff", labels_required=True)
            test, y = read_arff(part / "test_base.arff", labels_required=True)
            y = np.asarray(y)
            for name in OUTER_CANDIDATES:
                scores = score_risk(SPEC, fit(name, train), test, config)
                yield check(fold, name, y, scores)
                if name == selected[fold]["best"]:
                    yield check(fold, "selected", y, scores)
                if name == selected[fold]["tree"]:
                    yield check(fold, "step2_j48", y, scores)
            intermediate = Classifier(classname="weka.classifiers.trees.J48", options=["-C", ".15", "-M", "40", "-A"])
            intermediate.build_classifier(train)
            yield check(fold, "intermediate_j48", y, score_risk(SPEC, intermediate, test, config))
            print(f"Verified archived Weka scores for fold {fold}/10", flush=True)


def verify_report_evidence(code):
    root = code / "runs" / RUN_NAME
    evidence = read_json(root / "manifest.json")
    require_hashes(code, evidence["inputs"], PUBLIC_INPUTS)
    require_hashes(root, evidence["outputs"], ARTIFACTS)
    profile = read_json(code / PUBLIC_INPUTS[0])
    fields = read_json(root / "raw_fields.json")
    if (profile["raw_sha256"] != fields["raw_sha256"] or profile["raw_rows"] != fields["raw_rows"]
            or len(fields["field_occurrences"]) != 10 or sum(fields["stars"].values()) != profile["raw_rows"]
            or sum(fields["verification"].values()) != profile["raw_rows"]):
        raise ValueError("Raw-field summary disagrees with the pinned corpus")
    rows = read_rows(root / "weka_folds.csv")
    expected = {(str(fold), name) for fold in range(1, 11)
                for name in (*OUTER_CANDIDATES, "selected", "step2_j48", "intermediate_j48")}
    if len(rows) != len(expected) or {(row["fold"], row["model"]) for row in rows} != expected:
        raise ValueError("Unexpected Weka results in report evidence")
    return fields, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/Appliances.jsonl")
    args = parser.parse_args()
    profile = read_json(ROOT / PUBLIC_INPUTS[0])
    with staged_output(ROOT / "runs" / RUN_NAME) as stage:
        raw = audit_raw(args.raw, profile)
        write_json(stage / ARTIFACTS[0], raw)
        csv_out(stage / ARTIFACTS[1], list(weka_scores(ROOT)))
        write_json(stage / "manifest.json", {
            "inputs": {name: sha256_file(ROOT / name) for name in PUBLIC_INPUTS},
            "outputs": {name: sha256_file(stage / name) for name in ARTIFACTS},
        })
    verify_report_evidence(ROOT)

