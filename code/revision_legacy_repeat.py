"""Repeat the original PrefixSpan contrast separately from the richer ablation."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from config import load_config
from data_io import read_products, staged_output, write_json
from evaluation import table_for
from features import extend_matrix
from prefixspan import mine_patterns
from revision_experiment import ROOT, cat, csv_out, fit_and_score, measure, read_rows, paired_intervals

CONTRASTS = (("catboost_prefixspan", "catboost"), ("xgboost_prefixspan", "xgboost"))


def run(prepared, reference, config, out):
    table = table_for(read_products(prepared / "products.csv.gz"))
    labels = np.asarray(table.y)
    names = {model for contrast in CONTRASTS for model in contrast}
    metrics = []
    for row in read_rows(reference / "metrics_by_fold.csv"):
        if row["model"] in names:
            metrics.append({"repeat": 1, "fold": int(row["fold_id"]), "model": row["model"],
                            "n_train": int(row["n_train"]), "n_test": int(row["n_test"]), "ap_risk": float(row["ap_risk"])})
    for repeat, seed in ((2, 43), (3, 44)):
        for fold, (train, test) in enumerate(StratifiedKFold(10, shuffle=True, random_state=seed).split(table.base, labels), 1):
            patterns = mine_patterns(tuple(table.sequences[i] for i in train), **config["prefixspan"])
            extension = extend_matrix(table.base, table.sequences, patterns)
            for name, array in (("catboost", table.base), ("catboost_prefixspan", extension),
                                ("xgboost", table.base), ("xgboost_prefixspan", extension)):
                model = cat(config, seed) if name.startswith("catboost") else XGBClassifier(**dict(config["xgboost"], random_state=seed))
                score, _, _ = fit_and_score(model, (array[train], array[test]), labels[train])
                results = measure(labels[test], score, np.array(table.ids)[test])
                metrics.append({"repeat": repeat, "fold": fold, "model": name, "n_train": len(train),
                                "n_test": len(test), "ap_risk": results["ap_risk"]})
            print(f"Original-sequence sensitivity repeat {repeat} fold {fold:02}", flush=True)
    tests = paired_intervals(metrics, CONTRASTS)
    with staged_output(out) as stage:
        csv_out(stage / "metrics.csv", metrics)
        csv_out(stage / "paired_intervals.csv", tests)
        write_json(stage / "run_info.json", {"repeat_seeds": [42, 43, 44], "pairs_per_comparison": 30})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--reference", type=Path, default=ROOT / "runs/experiment_01")
    parser.add_argument("--config", type=Path, default=ROOT / "config.appliances.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.prepared, args.reference, load_config(args.config), args.out.resolve())
