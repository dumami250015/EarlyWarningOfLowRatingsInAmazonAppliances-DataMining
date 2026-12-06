"""Reproduce the remaining v5_2 statistical and stacked-encoder checks."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score, log_loss
from threadpoolctl import threadpool_limits

from data_io import read_json, read_products, sha256_file, staged_output, write_json
from evaluation import load_folds
from features import make_matrix
from revision_experiment import ROOT, csv_out, read_rows
from study_experiment import stratified
from study_features import GROUPS, NAMES, load_study
from study_minilm import REPO, REVISION, download
from study_v3 import probability, reduced_text
from study_v4 import require_hashes
from study_v5 import same_rows

SEED = 2026
DRAWS = 1000
SWAPS = 4096
NONINFERIORITY = -.001
TOKEN_LIMIT = 64
TEXT_PER_REVIEW = 6
CODE_RUNS = "runs/study_v5"
REFERENCE = "runs/study_cv"
PRODUCTS = "data/prepared/products.csv.gz"
FOLDS = "runs/experiment_01/folds.csv"
ANNUAL = "runs/study_v5/metrics.csv"
PUBLIC_INPUTS = {
    "review": (PRODUCTS, FOLDS, ANNUAL, f"{CODE_RUNS}/test.csv", f"{REFERENCE}/predictions.csv",
               f"{REFERENCE}/settings.csv", "runs/study_v3/variant_metrics.csv"),
    "minilm": (PRODUCTS, FOLDS, "runs/study_v3_minilm/manifest.json"),
}
OUTPUTS = {
    "review": ("annual_skill.csv", "month_swap.csv", "four_view_scores.csv", "four_view_folds.csv", "four_view_interval.csv"),
    "minilm": ("scores.csv", "folds.csv", "intervals.csv"),
}


def annual_skill(code):
    for record in read_rows(code / ANNUAL):
        if record["policy"] not in ("sigmoid", "ranking"):
            continue
        prevalence, ap, calibrated_loss, calibrated_brier = (
            float(record[key]) for key in ("prevalence", "ap", "sigmoid_log_loss", "sigmoid_brier"))
        constant_loss = log_loss([0, 1], [prevalence, prevalence], sample_weight=[1-prevalence, prevalence])
        yield {"origin": record["origin"], "model": record["model"], "n": int(record["n"]),
               "risk": int(record["risk"]), "prevalence": prevalence, "ap": ap,
               "ap_normalized": (ap - prevalence)/(1 - prevalence),
               "raw_log_loss_skill": float(record["log_loss_skill"]),
               "raw_brier_skill": float(record["brier_skill"]),
               "sigmoid_log_loss_skill": 1 - calibrated_loss/constant_loss,
               "sigmoid_brier_skill": 1 - calibrated_brier/(prevalence*(1 - prevalence))}


def month_swap(code):
    rows = [r for r in read_rows(code / CODE_RUNS / "test.csv") if r["origin"] == "2022"]
    months, codes = np.unique([row["month"] for row in rows], return_inverse=True)
    target = np.array([int(row["label"]) for row in rows])
    base, mixture = (np.array([float(row[name]) for row in rows]) for name in ("base", "mixture"))
    observed = average_precision_score(target, mixture) - average_precision_score(target, base)
    rng = np.random.default_rng(SEED)
    count = 0
    for selected in rng.integers(0, 2, size=(SWAPS, len(months)), dtype=np.int8):
        flag = selected[codes].astype(bool)
        a, b = np.where(flag, base, mixture), np.where(flag, mixture, base)
        change = average_precision_score(target, a) - average_precision_score(target, b)
        count += abs(change) >= abs(observed) - 1e-12
    return [{"origin": 2022, "n": len(rows), "months": len(months), "draws": SWAPS, "d_ap": observed,
             "p_two_sided": (1 + count)/(1 + SWAPS)}]


def paired_parent_intervals(rows, pairs):
    by_fold = defaultdict(list)
    for item in rows:
        by_fold[int(item["fold"])].append(item)
    models = tuple(dict.fromkeys(name for pair in pairs for name in pair))
    prepared = [(np.array([int(r["label"]) for r in grouped]),
                 {m: np.array([float(r[m]) for r in grouped]) for m in models})
                for _, grouped in sorted(by_fold.items())]
    if not all(len(np.unique(y)) == 2 for y, _ in prepared):
        raise ValueError("Every held-out fold must contain both classes")
    original = [{m: average_precision_score(y, s) for m, s in predictions.items()} for y, predictions in prepared]
    rng = np.random.default_rng(SEED)
    estimates = np.zeros((DRAWS, len(pairs)))
    for i in range(DRAWS):
        for y, scores in prepared:
            sample = rng.integers(0, len(y), len(y))
            result = {m: average_precision_score(y[sample], p[sample]) for m, p in scores.items()}
            estimates[i] += [(result[a] - result[b])/len(prepared) for a, b in pairs]
    lower, one_sided, upper = np.quantile(estimates, [.025, .05, .975], axis=0)
    for k, (a, b) in enumerate(pairs):
        yield {"candidate": a, "reference": b, "folds": len(prepared), "draws": DRAWS,
               "mean_ap_difference": np.mean([r[a] - r[b] for r in original]),
               "lower_95": lower[k], "lower_one_sided_95": one_sided[k], "upper_95": upper[k]}


def memberships(code, samples):
    locked = load_folds(code / FOLDS, samples)
    return np.array([locked[item.parent_asin] for item in samples])


def four_views(code, stage):
    data = load_study(code / "data/prepared", code / "data/revision_workspace", code / "data/study_workspace")
    membership = memberships(code, data.samples)
    archived = {r["parent_asin"]: r for r in read_rows(code / REFERENCE / "predictions.csv") if r["model"] == "log_text"}
    grid = {int(r["fold"]): float(r["log_text_c"]) for r in read_rows(code / REFERENCE / "settings.csv")
            if r["repeat"] == "1" and r["log_text_c"]}
    metrics = {(int(r["fold"]), r["model"]): float(r["ap_risk"])
               for r in read_rows(code / "runs/study_v3/variant_metrics.csv") if r["repeat"] == "1"}
    rating_columns = [NAMES.index(c) for g in ("dispersion", "recency") for c in GROUPS[g]]
    pruned = np.column_stack((np.eye(5)[data.ratings-1].sum(1), data.context[:, rating_columns]))
    predictions, scores = [], []
    for fold in range(1, 11):
        started = perf_counter()
        fit, test = np.flatnonzero(membership != fold), np.flatnonzero(membership == fold)
        yy = data.y[test]
        pairs = stratified(data.y, fit, 42)
        train_text, test_text = reduced_text(data, fit, test, pairs)
        small = probability(data.y[fit], np.column_stack((pruned[fit], train_text)),
                            np.column_stack((pruned[test], test_text)), grid[fold])
        full_rows = [archived[pid] for pid in data.ids[test]]
        if any(int(r["fold"]) != fold or int(r["label"]) != y for r, y in zip(full_rows, yy, strict=True)):
            raise ValueError("Archived full-text scores differ from the frozen fold")
        full = np.array([float(r["score"]) for r in full_rows])
        measured = (average_precision_score(yy, small), average_precision_score(yy, full))
        np.testing.assert_allclose(measured, [metrics[fold, name] for name in ("pruned_four_views", "log_text")],
                                   atol=1e-8, rtol=0, err_msg=f"Archived fold {fold}")
        scores.append({"fold": fold, "n": len(test), "four_view_ap": measured[0], "full_text_ap": measured[1],
                       "four_view_seconds": perf_counter() - started})
        predictions.extend({"fold": fold, "parent_asin": pid, "label": int(label), "four_view": p, "full_text": q}
                           for pid, label, p, q in zip(data.ids[test], yy, small, full, strict=True))
        print(f"Four-view pair reproduced for fold {fold}/10", flush=True)
    csv_out(stage / "four_view_scores.csv", predictions)
    csv_out(stage / "four_view_folds.csv", scores)
    result = list(paired_parent_intervals(predictions, (("four_view", "full_text"),)))[0]
    csv_out(stage / "four_view_interval.csv", [{**result, "margin": NONINFERIORITY,
                                               "passes": bool(result["lower_one_sided_95"] > NONINFERIORITY)}])


def balanced_tokens(title, body):
    """Reserve up to two pieces for title and use the remainder for review prose."""
    title_budget = min(2, len(title))
    return [*title[:title_budget], *body[:TEXT_PER_REVIEW-title_budget],
            *title[title_budget:TEXT_PER_REVIEW - min(len(body), TEXT_PER_REVIEW-title_budget)]]


def encode_balanced(code, samples, cache):
    import onnxruntime
    from tokenizers import Tokenizer

    cache.mkdir(parents=True, exist_ok=True)
    network, tokens = cache / "minilm_avx2.onnx", cache / "minilm_tokenizer.json"
    download("onnx/model_quint8_avx2.onnx", network)
    download("tokenizer.json", tokens)
    archived = read_json(code / "runs/study_v3_minilm/manifest.json")
    for name, item in (("network", network), ("tokenizer", tokens)):
        if sha256_file(item) != archived[f"{name}_sha256"]:
            raise ValueError(f"Pinned MiniLM {name} differs from the published evidence")
    tokenizer = Tokenizer.from_file(str(tokens))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    begin, end, pad = (tokenizer.token_to_id(token) for token in ("[CLS]", "[SEP]", "[PAD]"))
    runtime = onnxruntime.SessionOptions()
    runtime.intra_op_num_threads = 3
    runtime.inter_op_num_threads = 1
    model = onnxruntime.InferenceSession(str(network), sess_options=runtime, providers=["CPUExecutionProvider"])
    with gzip.open(code / "data/study_workspace/reviews.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if [s.parent_asin for s in samples] != [row[0] for row in rows] or any(len(row[1]) != 10 for row in rows):
        raise ValueError("MiniLM histories must match the product cohort")
    vectors, lengths = [], []
    since = perf_counter()
    for offset in range(0, len(rows), 64):
        batch = rows[offset:offset+64]
        payload = [part[:160] for _, reviews, _ in batch for title, body, *_ in reviews for part in (title, body)]
        encoded = [obj.ids for obj in tokenizer.encode_batch(payload, add_special_tokens=False)]
        encoded = [balanced_tokens(t, b) for t, b in zip(encoded[::2], encoded[1::2], strict=True)]
        offered = [[begin, *(piece for review in encoded[i:i+10] for piece in review), end]
                   for i in range(0, len(encoded), 10)]
        width = max(map(len, offered))
        if width > TOKEN_LIMIT:
            raise ValueError("MiniLM sequence exceeds the predeclared limit")
        ids = np.full((len(offered), width), pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, seq in enumerate(offered):
            ids[i, :len(seq)] = seq
            mask[i, :len(seq)] = 1
            lengths.append(len(seq))
        fields = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = model.run(None, {inp.name: fields[inp.name] for inp in model.get_inputs()})[0]
        mean = (hidden * mask[..., None]).sum(1)/mask.sum(1, keepdims=True)
        vectors.append(mean/np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-9))
        if offset % 4096 == 0:
            print(f"MiniLM encoded {offset + len(batch):,}/{len(rows):,} histories", flush=True)
    return np.vstack(vectors), {"encode_seconds": perf_counter() - since, "max_tokens": TOKEN_LIMIT,
                               "median_tokens": float(np.median(lengths)), "review_token_quota": TEXT_PER_REVIEW,
                               "repository": REPO, "revision": REVISION,
                               "encoder_sha256": sha256_file(network), "tokenizer_sha256": sha256_file(tokens)}


def embedding_scores(embeddings, y, train, test):
    oof = np.full(len(train), np.nan)
    for fit_pos, out_pos in stratified(y, train, 42):
        fit, held = train[fit_pos], train[out_pos]
        oof[out_pos] = probability(y[fit], embeddings[fit], embeddings[held])
    if not np.isfinite(oof).all():
        raise ValueError("Embedding stack left an outer-training parent unscored")
    return oof, probability(y[train], embeddings[train], embeddings[test])


def minilm(code, stage):
    samples = read_products(code / PRODUCTS)
    target = np.array([int(s.label == "RISK") for s in samples])
    membership = memberships(code, samples)
    vector, metadata = encode_balanced(code, samples, code / ".downloads/v3_minilm")
    numeric = read_rows(code / "data/revision_workspace/history_context.csv")
    if [s.parent_asin for s in samples] != [r["parent_asin"] for r in numeric]:
        raise ValueError("MiniLM numeric context differs from the product cohort")
    context = np.column_stack((make_matrix(s.history for s in samples), [[float(r[k]) for k in NAMES[6:]] for r in numeric]))
    predictions, metrics = [], []
    for fold in range(1, 11):
        start = perf_counter()
        train, test = np.flatnonzero(membership != fold), np.flatnonzero(membership == fold)
        y, yy = target[train], target[test]
        context_score = probability(y, context[train], context[test])
        direct = probability(y, np.column_stack((context[train], vector[train])),
                             np.column_stack((context[test], vector[test])))
        train_score, test_score = embedding_scores(vector, target, train, test)
        stack = probability(y, np.column_stack((context[train], train_score)), np.column_stack((context[test], test_score)))
        metrics.append({"fold": fold, "n": len(test), "context_ap": average_precision_score(yy, context_score),
                        "direct_ap": average_precision_score(yy, direct), "stack_ap": average_precision_score(yy, stack),
                        "fit_and_score_seconds": perf_counter() - start})
        predictions.extend({"fold": fold, "parent_asin": samples[i].parent_asin, "label": int(target[i]),
                            "context": a, "direct": b, "stack": c}
                           for i, a, b, c in zip(test, context_score, direct, stack, strict=True))
    csv_out(stage / "scores.csv", predictions)
    csv_out(stage / "folds.csv", metrics)
    csv_out(stage / "intervals.csv", list(paired_parent_intervals(predictions, (("direct", "context"), ("stack", "context"), ("stack", "direct")))))
    return metadata


def verify_review(code, stage, name):
    saved = read_json(stage / "manifest.json")
    if saved["part"] != name:
        raise ValueError("Unexpected review result type")
    require_hashes(code, saved["inputs"], PUBLIC_INPUTS[name])
    require_hashes(stage, saved["outputs"], OUTPUTS[name])
    if name == "review":
        same_rows(list(annual_skill(code)), stage / "annual_skill.csv")
    else:
        prior = read_json(code / "runs/study_v3_minilm/manifest.json")
        if (saved["encoder_sha256"] != prior["network_sha256"]
                or saved["tokenizer_sha256"] != prior["tokenizer_sha256"]
                or saved["max_tokens"] != TOKEN_LIMIT):
            raise ValueError("MiniLM evidence does not use the pinned model and token limit")
    candidates = ("four_view", "full_text") if name == "review" else ("context", "direct", "stack")
    scores = read_rows(stage / ("four_view_scores.csv" if name == "review" else "scores.csv"))
    metrics = read_rows(stage / ("four_view_folds.csv" if name == "review" else "folds.csv"))
    samples = read_products(code / PRODUCTS)
    assignments = memberships(code, samples)
    observed = {r["parent_asin"]: r for r in scores}
    if len(samples) != len(observed) or len(scores) != len(observed) or len(metrics) != 10:
        raise ValueError("Review comparison requires one held-out score row per product")
    for row, sample, actual in ((observed[s.parent_asin], s, f) for s, f in zip(samples, assignments, strict=True)):
        if int(row["fold"]) != actual or int(row["label"]) != (sample.label == "RISK"):
            raise ValueError(f"Held-out review score has a mismatched fold or label: {sample.parent_asin}")
    for fold, metric in enumerate(metrics, 1):
        current = [r for r in scores if int(r["fold"]) == fold]
        labels = [int(r["label"]) for r in current]
        if int(metric["fold"]) != fold or int(metric["n"]) != len(current):
            raise ValueError(f"Incorrect observation count for review fold {fold}")
        for model in candidates:
            values = np.array([float(r[model]) for r in current])
            if not np.all((values >= 0) & (values <= 1)):
                raise ValueError(f"Invalid {model} probability")
            np.testing.assert_allclose(average_precision_score(labels, values), float(metric[f"{model}_ap"]), rtol=0, atol=1e-10)
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=tuple(OUTPUTS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--package-dir", type=Path)
    args = parser.parse_args()
    if args.package_dir:
        sys.path.append(str(args.package_dir.resolve()))
    with staged_output(args.out.resolve()) as stage, threadpool_limits(limits=2):
        begin = perf_counter()
        extra = {}
        if args.part == "review":
            csv_out(stage / "annual_skill.csv", list(annual_skill(ROOT)))
            csv_out(stage / "month_swap.csv", month_swap(ROOT))
            four_views(ROOT, stage)
        else:
            extra = minilm(ROOT, stage)
        write_json(stage / "manifest.json", {"part": args.part, "seconds": perf_counter()-begin, **extra,
                   "inputs": {p: sha256_file(ROOT / p) for p in PUBLIC_INPUTS[args.part]},
                   "outputs": {p: sha256_file(stage / p) for p in OUTPUTS[args.part]}})
        verify_review(ROOT, stage, args.part)

