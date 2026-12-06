"""Exercise relative and absolute command paths and load the shipped model binaries."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from config import load_config
from data_io import read_json, read_products, sha256_file, staged_output, write_json
from models import REGISTRY, read_arff, runtime, score_risk
from revision_experiment import ROOT, csv_out, read_rows
from study_v4 import require_hashes

BOUND = ("runs/study_v5/deployment/metadata.json", "runs/study_v3_weka/DECISIONTREE.model",
         "runs/study_v3_weka/WEKA_LOGISTIC.model", "runs/experiment_01/fold_01/train_base.arff",
         "runs/experiment_01/fold_01/test_base.arff", "runs/experiment_01/fold_01/train_products.csv.gz",
         "runs/experiment_01/fold_01/test_products.csv.gz", "data/demo_text_history.json")
MODELS = ("tree", "logistic")


def execute(code, argv, cwd, runner=None):
    command = [sys.executable, "-B", *map(str, argv)] if runner is None else [str(runner), *map(str, argv)]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
           "PROJECT_PYTHON": Path(sys.executable).as_posix()}
    result = subprocess.run(command, cwd=cwd, capture_output=True, encoding="utf-8", env=env, timeout=120)
    if result.returncode:
        raise RuntimeError(f"Replay failed: {result.stderr}\n{result.stdout}")
    return result.stdout


def intermediate_tree(code, path):
    from weka.classifiers import Classifier

    config = load_config(code / "config.appliances.json")
    data = code / "runs/experiment_01"
    rows = []
    with runtime((REGISTRY["j48"],), config):
        for fold in range(1, 11):
            source = data / f"fold_{fold:02}"
            train, _ = read_arff(source / "train_base.arff", labels_required=True)
            hold, y = read_arff(source / "test_base.arff", labels_required=True)
            model = Classifier(classname="weka.classifiers.trees.J48", options=["-C", ".15", "-M", "40", "-A"])
            started = perf_counter()
            model.build_classifier(train)
            fit_ms = (perf_counter() - started) * 1000
            started = perf_counter()
            p = score_risk(REGISTRY["j48"], model, hold, config)
            score_ms = (perf_counter() - started) * 1000
            rows.append({"fold": fold, "ap": average_precision_score(y, p), "accuracy": np.mean((p >= .5) == y),
                         "fit_ms": fit_ms, "score_ms": score_ms})
    csv_out(path, rows)
    return rows


def replay(code, output, shell=None, extra_weka=False):
    root = code.parent
    demo = code / "data/demo_text_history.json"
    source = code / "runs/experiment_01/fold_01"
    bundle = code / "runs/study_v3_weka"
    model_file = code / "study_model.py"
    script = model_file.relative_to(root)
    relative_demo = demo.relative_to(root)
    prediction = json.loads(execute(code, [script, "predict", "--input", relative_demo, "--policy", "cost"], root))
    absolute = json.loads(execute(code, [model_file, "predict", "--input", demo, "--bundle",
                                        code / "runs/study_v5/deployment", "--policy", "cost"], code))
    if prediction != absolute or absolute["threshold"] != .25:
        raise ValueError("Calibrated prediction differs across invocation paths")
    with TemporaryDirectory(prefix="v5 replay with spaces ", dir=root) as scratch:
        work = Path(scratch)
        raw = read_json(demo)
        other = [{**row, "parent_asin": "DEMO-B"} for row in raw]
        batch = work / "demo batch.json"
        write_json(batch, [other, raw])
        queue_rel = json.loads(execute(code, [script, "queue", "--input", batch.relative_to(root),
                                              "--limit", 1, "--policy", "cost"], root))
        queue_abs = json.loads(execute(code, [model_file, "queue", "--input", batch, "--limit", 1,
                          "--policy", "cost", "--bundle", code / "runs/study_v5/deployment"], work))
        valid = [r["selected"] for r in queue_rel["items"]]
        if (queue_rel != queue_abs or queue_rel["items"][0]["parent_asin"] != raw[0]["parent_asin"]
                or valid != [prediction["predicted_label"] == "RISK", False]):
            raise ValueError("Calibrated queue differs across invocation paths")
        split_evidence = {}
        for kind, tail in (("arff", "base.arff"), ("products", "products.csv.gz")):
            inputs = [work / f"{split}_{tail}" for split in ("train", "test")]
            for loc in inputs:
                shutil.copy2(source / loc.name, loc)
            mode = ["evaluate-split", "--input-format", kind, "--config",
                    (code / "config.appliances.json").relative_to(root), "--models", "j48"]
            paths = []
            for relative in (True, False):
                out = work / (f"relative_{kind}" if relative else f"absolute_{kind}")
                locs = [path.relative_to(root) if relative else path for path in (*inputs, out)]
                execute(code, [(code / "main.py").relative_to(root), *mode, "--train", locs[0],
                               "--test", locs[1], "--out", locs[2]], root)
                paths.append(out / "predictions.csv")
            if sha256_file(paths[0]) != sha256_file(paths[1]):
                raise ValueError(f"{kind} predictions differ across invocation paths")
            split_evidence[kind] = {"n": len(read_rows(paths[0])), "predictions_sha256": sha256_file(paths[0])}
        shell_result = None
        if shell:
            shell_out = work / "posix arff"
            config = code / "config.appliances.json"
            train_arff, test_arff = (work / f"{split}_base.arff" for split in ("train", "test"))
            execute(code, [code / "run.sh", "evaluate-split", "--input-format", "arff", "--config", config,
                           "--models", "j48", "--train", train_arff, "--test", test_arff, "--out", shell_out],
                    work, runner=shell)
            shell_scores = shell_out / "predictions.csv"
            shell_result = {"platform": platform.system(), "n": len(read_rows(shell_scores)),
                            "predictions_sha256": sha256_file(shell_scores)}
            if any(shell_result[k] != split_evidence["arff"][k] for k in ("n", "predictions_sha256")):
                raise ValueError("POSIX launcher and direct ARFF predictions differ")
        weka = {}
        for method in MODELS:
            args = ["--bundle", bundle, "--config", code / "config.appliances.json", "--model", method,
                    "--predict", code / "data/demo_history.json"]
            weka[method] = json.loads(execute(code, [code / "study_weka.py", *args], work))
        info = {"platform": platform.system(), "python": platform.python_version(),
                "relative_absolute_prediction_match": True, "relative_absolute_queue_match": True,
                "split_paths": split_evidence,
                "linux_executed": platform.system() == "Linux" and shell_result is not None,
                "shell_check": shell_result, "prediction": prediction, "queue": queue_rel,
                "weka": weka, "inputs": {name: sha256_file(code / name) for name in BOUND}}
        if extra_weka:
            checks = output.with_name("intermediate_tree.csv")
            intermediate_tree(code, checks)
            info["intermediate_weka_sha256"] = sha256_file(checks)
    write_json(output, info)
    return info


def verify_replay(code, evidence):
    replay = read_json(evidence)
    require_hashes(code, replay["inputs"], BOUND)
    n_test = len(read_products(code / "runs/experiment_01/fold_01/test_products.csv.gz"))
    if (not all(replay[f"relative_absolute_{name}_match"] for name in ("prediction", "queue"))
            or set(replay["split_paths"]) != {"arff", "products"}
            or any(row["n"] != n_test for row in replay["split_paths"].values())
            or replay["intermediate_weka_sha256"] != sha256_file(evidence.with_name("intermediate_tree.csv"))):
        raise ValueError("Incomplete invocation path audit")
    shell_result = replay["shell_check"]
    if isinstance(shell_result, dict):
        expected = {**replay["split_paths"]["arff"], "platform": replay["platform"]}
        if shell_result != expected or replay["linux_executed"] != (replay["platform"] == "Linux"):
            raise ValueError("POSIX launcher validation differs from direct invocation")
    return replay


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shell", type=Path)
    args = parser.parse_args()
    shell = args.shell or (shutil.which("sh") if platform.system() == "Linux" else None)
    with threadpool_limits(limits=2), staged_output(args.out.resolve()) as stage:
        result = replay(ROOT, stage / "verification.json", shell, extra_weka=True)
        verify_replay(ROOT, stage / "verification.json")
        print(json.dumps(result, ensure_ascii=True))

