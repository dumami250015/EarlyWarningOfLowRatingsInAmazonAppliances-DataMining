"""Separate MLP and Conv1D comparisons on the fixed outer product folds."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn

from config import load_config
from data_io import product_digest, read_products, sha256_file, staged_output, write_csv, write_json
from evaluation import METRIC_FIELDS, PRED_FIELDS, audit_predictions, classify_scores, compute_metrics, elapsed, load_folds, summarize, table_for
from features import extend_matrix
from models import ModelSpec, REGISTRY, fit_model, score_risk
from prefixspan import mine_patterns

ROOT = Path(__file__).resolve().parent
CONTROLS = {"catboost_history": "catboost", "xgboost_history": "xgboost"}
IDS = ("mlp", "mlp_prefixspan", "mlp_history", "cnn1d_history", *CONTROLS)
BATCH = 512


class ReviewNetwork(nn.Module):
    def __init__(self, mode, width):
        super().__init__()
        self.encoder = None
        if mode == "cnn1d_history":
            self.encoder = nn.Sequential(nn.Conv1d(6, 16, 3, padding=1), nn.ReLU(),
                                         nn.Conv1d(16, 16, 3, padding=1), nn.ReLU(), nn.Flatten())
            self.head = nn.Sequential(nn.Linear(width + 160, 16), nn.ReLU(), nn.Linear(16, 1))
        else:
            self.head = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 16),
                                      nn.ReLU(), nn.Linear(16, 1))

    def forward(self, numeric, sequence):
        if self.encoder is not None:
            numeric = torch.cat((numeric, self.encoder(sequence)), dim=1)
        return self.head(numeric).flatten()


def inputs(samples, base):
    stars = np.array([sample.history.ratings for sample in samples], dtype=int)
    times = np.array([sample.history.timestamps_ms for sample in samples], dtype=np.int64)
    gaps = np.log1p(np.diff(times, axis=1) / 86_400_000)
    raw = np.column_stack((base, stars, gaps))
    channel_gap = np.column_stack((np.zeros(len(stars)), gaps))[:, :, None]
    sequence = np.concatenate((np.eye(5)[stars - 1], channel_gap), axis=2).transpose(0, 2, 1)
    return raw, sequence


def tensors(x, seq, scaler):
    numeric = x.astype(np.float32, copy=True)
    width = len(scaler.mean_)
    numeric[:, :width] = scaler.transform(x[:, :width])
    return torch.from_numpy(numeric), torch.from_numpy(seq.astype(np.float32))


def scores_for(model, x, seq):
    model.eval()
    with torch.inference_mode():
        chunks = [torch.sigmoid(model(a, b)) for a, b in zip(x.split(BATCH), seq.split(BATCH), strict=True)]
    return torch.cat(chunks).numpy()


def fit_neural(mode, x, seq, truth, width, seed, epochs, validation=None):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    scale = StandardScaler().fit(x[:, :width])
    model = ReviewNetwork(mode, x.shape[1])
    numeric, sequence = tensors(x, seq, scale)
    target = torch.from_numpy(truth.astype(np.float32))
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best, best_epoch, curve = -1, 0, []
    if validation is not None:
        vx, vseq, vy = validation
        val_numeric, val_sequence = tensors(vx, vseq, scale)
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(x), generator=rng).split(BATCH):
            optimizer.zero_grad()
            loss = criterion(model(numeric[batch], sequence[batch]), target[batch])
            loss.backward()
            optimizer.step()
        if validation is not None:
            ap = float(average_precision_score(vy, scores_for(model, val_numeric, val_sequence)))
            curve.append(ap)
            if ap > best + 1e-12:
                best, best_epoch = ap, epoch
            if epoch - best_epoch >= 4:
                break
    return model, scale, best_epoch, curve


def neural_trial(mode, outer_x, inner_x, sequence, y, train, test, inner_train, val, fold, epochs, folder):
    width = outer_x.shape[1] if mode == "mlp_history" else 6
    seed = 42 + fold
    start = perf_counter()
    _, _, epoch, curve = fit_neural(mode, inner_x[inner_train], sequence[inner_train], y[inner_train],
                                   width, seed, epochs, (inner_x[val], sequence[val], y[val]))
    selection = {"selected_epoch": epoch, "validation_ap_by_epoch": curve, "search_ms": elapsed(start)}
    start = perf_counter()
    model, scale, _, _ = fit_neural(mode, outer_x[train], sequence[train], y[train], width, seed, epoch)
    fit_ms = elapsed(start)
    start = perf_counter()
    x, seq = tensors(outer_x[test], sequence[test], scale)
    scores = scores_for(model, x, seq)
    predict_ms = elapsed(start)
    path = folder / f"{mode}.pt"
    torch.save({"mode": mode, "width": outer_x.shape[1], "weights": model.state_dict(),
                "scaler_mean": scale.mean_.tolist(), "scaler_scale": scale.scale_.tolist(), "epoch": epoch}, path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    restored = ReviewNetwork(mode, saved["width"])
    restored.load_state_dict(saved["weights"])
    if not np.allclose(scores_for(restored, x[:8], seq[:8]), scores[:8], rtol=1e-6, atol=1e-7):
        raise RuntimeError(f"Checkpoint reload changed {mode} scores in fold {fold}")
    return scores, fit_ms, predict_ms, selection


def run(products, folds_file, config, out, only_fold, epochs):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    samples = read_products(products)
    table = table_for(samples)
    partitions = load_folds(folds_file, samples)
    raw, seq = inputs(samples, table.base)
    no_seq = np.empty((len(samples), 0, 0), dtype=np.float32)
    predictions, metrics, expected = [], [], {}
    specs = [ModelSpec(name, "", False, "") for name in IDS]
    with staged_output(out) as stage:
        for fold in [only_fold] if only_fold else range(1, 11):
            mask = np.array([partitions[pid] == fold for pid in table.ids])
            train, test = np.flatnonzero(~mask), np.flatnonzero(mask)
            expected[fold] = tuple((table.ids[i], int(table.y[i])) for i in test)
            choose, check = next(StratifiedShuffleSplit(n_splits=1, test_size=.15, random_state=42 + fold)
                                 .split(table.base[train], table.y[train]))
            inner_train, val = train[choose], train[check]
            outer_patterns = mine_patterns(tuple(table.sequences[i] for i in train), **config["prefixspan"])
            inner_patterns = mine_patterns(tuple(table.sequences[i] for i in inner_train), **config["prefixspan"])
            outer_ext = extend_matrix(table.base, table.sequences, outer_patterns)
            inner_ext = extend_matrix(table.base, table.sequences, inner_patterns)
            folder = stage / f"fold_{fold:02}"
            folder.mkdir()
            write_json(folder / "patterns.json", outer_patterns)
            write_json(folder / "inner_patterns.json", inner_patterns)
            validation = {"inner_validation_ids": [table.ids[i] for i in val], "models": {}}
            for mode in IDS:
                n_patterns = 0
                if mode in CONTROLS:
                    matrix, spec = raw, REGISTRY[CONTROLS[mode]]
                    start = perf_counter()
                    model = fit_model(spec, raw[train], table.y[train], config)
                    fit_ms = elapsed(start)
                    start = perf_counter()
                    scores = score_risk(spec, model, raw[test], config)
                    predict_ms = elapsed(start)
                else:
                    matrix = raw if mode == "mlp_history" else table.base
                    inner_matrix = matrix
                    if mode == "mlp_prefixspan":
                        matrix, inner_matrix = outer_ext, inner_ext
                        n_patterns = len(outer_patterns["patterns"])
                    signal = seq if mode == "cnn1d_history" else no_seq
                    scores, fit_ms, predict_ms, picked = neural_trial(mode, matrix, inner_matrix, signal, table.y,
                                                                     train, test, inner_train, val, fold, epochs, folder)
                    validation["models"][mode] = picked
                y_hat = classify_scores(scores, config["risk_threshold"])
                predictions.extend(dict(zip(PRED_FIELDS, (fold, table.ids[i], mode, int(table.y[i]), int(label), float(score))))
                                   for i, label, score in zip(test, y_hat, scores, strict=True))
                metrics.append({"fold_id": fold, "model": mode, "n_train": len(train), "n_test": len(test),
                                "n_positive_test": int(sum(table.y[test])), "n_patterns": n_patterns,
                                "n_features": 66 if mode == "cnn1d_history" else matrix.shape[1],
                                **compute_metrics(table.y[test], scores, y_hat), "fit_ms": fit_ms, "predict_ms": predict_ms,
                                "predict_ms_per_product": predict_ms / len(test), "sequence_plus_predict_ms_per_product": None})
            write_json(folder / "epoch_selection.json", validation)
            print(f"Completed neural and matched-history controls fold {fold:02}", flush=True)
        write_csv(stage / "predictions.csv", PRED_FIELDS, predictions)
        audit_predictions(stage / "predictions.csv", specs, expected, metrics, config["risk_threshold"])
        write_csv(stage / "metrics_by_fold.csv", METRIC_FIELDS, metrics)
        summary = summarize(metrics, specs)
        write_csv(stage / "summary.csv", tuple(summary[0]), summary)
        write_json(stage / "run_info.json", {"mode": "neural_supplement", "complete_cv": only_fold is None,
                   "products_sha256": product_digest(products, config), "folds_sha256": sha256_file(folds_file),
                   "models": IDS, "folds": list(expected), "torch": torch.__version__, "max_epochs": epochs,
                   "seed": 42, "thread_count": 2, "batch_size": BATCH,
                   "history_input": "Six base columns, 10 star values and 9 log1p(day gaps); CNN one-hot encodes the same information"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--products", type=Path, default=ROOT / "data" / "prepared" / "products.csv.gz")
    cli.add_argument("--folds-file", type=Path, default=ROOT / "runs" / "experiment_01" / "folds.csv")
    cli.add_argument("--config", type=Path, default=ROOT / "config.appliances.json")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--fold", type=int, choices=range(1, 11))
    cli.add_argument("--max-epochs", type=int, choices=range(1, 101), default=20)
    args = cli.parse_args()
    run(args.products.resolve(), args.folds_file.resolve(), load_config(args.config), args.out.resolve(), args.fold, args.max_epochs)
