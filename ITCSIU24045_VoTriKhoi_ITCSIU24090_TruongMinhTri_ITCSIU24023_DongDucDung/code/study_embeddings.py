"""A fold-local latent semantic text baseline on the archived product partition."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from data_io import read_products, staged_output
from evaluation import load_folds
from revision_experiment import ROOT, csv_out
from study_experiment import logistic
from study_features import TOKENIZE


def run(prepared, revision, reference, output):
    samples = read_products(prepared / "products.csv.gz")
    y = np.array([s.label == "RISK" for s in samples], dtype=int)
    folds = load_folds(reference / "folds.csv", samples)
    assignment = np.array([folds[s.parent_asin] for s in samples])
    with gzip.open(revision / "history_text.jsonl.gz", "rt", encoding="utf-8") as stream:
        docs = [json.loads(line) for line in stream]
    if [row[0] for row in docs] != [s.parent_asin for s in samples]:
        raise ValueError("Latent semantic analysis input order is inconsistent")
    x = TOKENIZE.transform(doc for _, doc in docs)
    rows = []
    with staged_output(output) as stage, threadpool_limits(limits=1):
        for fold in range(1, 11):
            train, test = assignment != fold, assignment == fold
            tfidf = TfidfTransformer(sublinear_tf=True).fit(x[train])
            train_x = tfidf.transform(x[train])
            basis = TruncatedSVD(n_components=24, n_iter=3, random_state=42).fit(train_x)
            classifier = logistic(.5).fit(basis.transform(train_x), y[train])
            scores = classifier.predict_proba(basis.transform(tfidf.transform(x[test])))[:, 1]
            rows.append({"fold": fold, "model": "latent_semantic_24", "ap": average_precision_score(y[test], scores),
                         "roc_auc": roc_auc_score(y[test], scores)})
            print(f"Latent semantic fold {fold:02}", flush=True)
        csv_out(stage / "metrics.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--revision", type=Path, default=ROOT / "data/revision_workspace")
    parser.add_argument("--reference", type=Path, default=ROOT / "runs/experiment_01")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.prepared, args.revision, args.reference, args.out.resolve())
