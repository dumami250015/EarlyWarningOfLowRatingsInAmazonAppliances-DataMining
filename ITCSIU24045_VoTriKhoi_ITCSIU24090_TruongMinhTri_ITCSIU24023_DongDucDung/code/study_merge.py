"""Publish a complete study from disjoint, provenance-matched CV parts."""
import argparse
from collections import defaultdict
from pathlib import Path

from data_io import read_json, staged_output, write_json
from revision_experiment import csv_out, read_rows
from study_experiment import PRIMARY, compare, summarize


def merge(parts, out):
    manifests = [read_json(path / "manifest.json") for path in parts]
    comparable = {key: value for key, value in manifests[0].items() if key not in ("complete", "part")}
    data = defaultdict(list)
    partitions = set()
    for path, manifest in zip(parts, manifests, strict=True):
        if {key: value for key, value in manifest.items() if key not in ("complete", "part")} != comparable:
            raise ValueError(f"Different experiment provenance: {path}")
        repeat, first, last = manifest["part"]
        expected = {(repeat, fold) for fold in range(first, last + 1)}
        if partitions & expected:
            raise ValueError(f"Overlapping experiment part: {path}")
        partitions |= expected
        rows = read_rows(path / "metrics.csv")
        if {(int(r["repeat"]), int(r["fold"])) for r in rows} != expected:
            raise ValueError(f"Incomplete experiment part: {path}")
        for row in rows:
            data["metrics"].append({key: (text if key == "model" else int(text) if key in
                                   ("repeat", "fold", "n_train", "n_test") else float(text)) for key, text in row.items()})
        for name in ("predictions", "thresholds", "budget", "cost", "slices", "settings", "patterns",
                     "feature_ablation", "explanations", "top_terms"):
            source = path / f"{name}.csv"
            if source.is_file():
                data[name].extend(read_rows(source))
    expected = {(repeat, fold) for repeat in (1, 2, 3) for fold in range(1, 11)}
    for model in PRIMARY:
        rows = [(r["repeat"], r["fold"]) for r in data["metrics"] if r["model"] == model]
        if len(rows) != len(expected) or set(rows) != expected:
            raise ValueError(f"Missing or duplicated repeated metrics: {model}")
    with staged_output(out) as stage:
        for name, rows in data.items():
            if rows:
                csv_out(stage / f"{name}.csv", rows)
        csv_out(stage / "summary.csv", summarize(data["metrics"]))
        csv_out(stage / "contrasts.csv", compare(data["metrics"]))
        write_json(stage / "manifest.json", {**comparable, "complete": True, "part": None})
        write_json(stage / "oracle.json", read_json(parts[0] / "oracle.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=Path, required=True, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    merge(args.part, args.out.resolve())
