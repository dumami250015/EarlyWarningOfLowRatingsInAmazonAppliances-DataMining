"""Optional frozen MiniLM sensitivity on short, observed review text."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter
from urllib.request import urlopen

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from data_io import read_json, read_products, sha256_file, staged_output, write_json
from evaluation import load_folds
from features import make_matrix
from revision_experiment import ROOT, csv_out, read_rows
from study_features import NAMES
from study_v3 import probability

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
REPO = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"


def download(relative_path, destination):
    if destination.exists():
        return
    partial = destination.with_suffix(".download")
    with urlopen(f"{REPO}/resolve/{REVISION}/{relative_path}", timeout=60) as response, partial.open("wb") as output:
        shutil.copyfileobj(response, output)
    partial.replace(destination)


def run(code, cache, stage):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    start = perf_counter()
    cache.mkdir(parents=True, exist_ok=True)
    network, tokens = cache / "minilm_avx2.onnx", cache / "minilm_tokenizer.json"
    download("onnx/model_quint8_avx2.onnx", network)
    download("tokenizer.json", tokens)
    tokenizer = Tokenizer.from_file(str(tokens))
    tokenizer.enable_truncation(max_length=48)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    model = ort.InferenceSession(str(network), sess_options=options, providers=["CPUExecutionProvider"])
    prepared = code / "data/prepared"
    workspace = code / "data/study_workspace"
    samples = read_products(prepared / "products.csv.gz")
    with gzip.open(workspace / "reviews.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if [s.parent_asin for s in samples] != [r[0] for r in rows]:
        raise ValueError("History and embedding product order differ")
    texts = [". ".join([*(r[0] for r in reviews[-3:]), reviews[-1][1]]) for _, reviews, _ in rows]
    result = []
    for offset in range(0, len(texts), 64):
        batch = tokenizer.encode_batch(texts[offset:offset+64])
        mask = np.array([v.attention_mask for v in batch], dtype=np.int64)
        fields = {"input_ids": np.array([v.ids for v in batch], dtype=np.int64), "attention_mask": mask,
                  "token_type_ids": np.array([v.type_ids for v in batch], dtype=np.int64)}
        hidden = model.run(None, {v.name: fields[v.name] for v in model.get_inputs()})[0]
        pooled = (hidden*mask[:, :, None]).sum(1)/mask.sum(1)[:, None]
        result.append(pooled/np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9))
    elapsed = perf_counter()-start
    embeddings = np.vstack(result)
    context_rows = read_rows(code / "data/revision_workspace/history_context.csv")
    if [s.parent_asin for s in samples] != [r["parent_asin"] for r in context_rows]:
        raise ValueError("Numeric context and embedding product order differ")
    n = make_matrix(s.history for s in samples)
    x = np.column_stack((n, [[float(r[k]) for k in NAMES[6:]] for r in context_rows]))
    truth = np.array([s.label == "RISK" for s in samples], dtype=int)
    source = code / "runs/experiment_01/folds.csv"
    labels = load_folds(source, samples)
    membership = np.array([labels[s.parent_asin] for s in samples])
    rows = []
    for fold in range(1, 11):
        tr, te = membership != fold, membership == fold
        for name, matrix in (("context", x), ("embedding_only", embeddings), ("context_embedding", np.column_stack((x, embeddings)))):
            p = probability(truth[tr], matrix[tr], matrix[te])
            rows.append({"repeat": 1,"fold": fold,"model": name,"ap_risk": average_precision_score(truth[te],p),
                         "roc_auc": roc_auc_score(truth[te],p),"n_test": int(te.sum()),"n_train": int(tr.sum())})
    csv_out(stage / "metrics.csv", rows)
    write_json(stage / "manifest.json", {"repo": REPO, "revision": REVISION, "network_sha256":sha256_file(network),
               "tokenizer_sha256":sha256_file(tokens),"seconds":elapsed, "products_sha256":read_json(workspace/"manifest.json")["products_sha256"],
               "folds_sha256":sha256_file(source)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--package-dir", type=Path)
    args = parser.parse_args()
    if args.package_dir:
        sys.path.append(str(args.package_dir.resolve()))
    with staged_output(args.out.resolve()) as stage, threadpool_limits(limits=2):
        run(ROOT, ROOT / ".downloads/v3_minilm", stage)
