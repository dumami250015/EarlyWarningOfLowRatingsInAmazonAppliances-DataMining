"""Fit review-rating text features from reusable, parent-indexed word counts."""
import argparse
from hashlib import blake2b
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer

from config import load_config, utc_ms
from data_io import read_json, read_products, sha256_file, staged_output, write_json
from preparation import normalize_review
from revision_data import text_field
from revision_experiment import ROOT
from study_features import documents, review_indices

VECTORIZER = HashingVectorizer(n_features=2**13, alternate_sign=False, norm=None,
                              stop_words="english", ngram_range=(1, 2), strip_accents="unicode", dtype=np.float32)
PATTERNS = {
    "durability": r"\b(?:after|within)\s+(?:\d+|[a-z]+)\s+(?:weeks?|months?|years?)\b",
    "failure": r"\b(?:stopped working|quit working|died|broke|broken)\b",
    "leak": r"\b(?:leak|leaks|leaking|leaked)\b",
    "fit": r"\b(?:doesn.t fit|didn.t fit|won.t fit|wrong size|incompatible)\b",
    "part": r"\b(?:wrong part|missing part|missing pieces?|defective part)\b",
}
SIGNALS = ("complaint_max", "complaint_mean", "complaint_top2", "complaint_last3",
           "hidden_max", "hidden_count", "text_rating_gap")


def lexicon(reviews):
    rules = [re.compile(rule, re.I) for rule in PATTERNS.values()]
    return np.array([[sum(bool(rule.search(text)) for text in product) for rule in rules] for product in reviews])


def prepare(raw, prepared, config, output, before=None):
    start = perf_counter()
    source = read_json(prepared / "source_manifest.json")
    products = prepared / "products.csv.gz"
    if sha256_file(raw) != source["raw_sha256"] or sha256_file(products) != source["products_sha256"]:
        raise ValueError("Input does not match the pinned source and cohort")
    ids = {sample.parent_asin: i for i, sample in enumerate(read_products(products))}
    shape = (2 * (len(ids) + 1), VECTORIZER.n_features)
    windows = (config["timestamp_field"], 1000 if config["timestamp_unit"] == "s" else 1,
               utc_ms(config["timestamp_min_utc"]), utc_ms(config["timestamp_max_exclusive_utc"]))
    seen, texts, targets, levels = set(), [], [], []
    review_counts = np.zeros(shape[0], dtype=np.int64)

    def flush():
        matrix = VECTORIZER.transform(texts).tocoo()
        row_for_review = np.asarray(targets)
        batch = csr_matrix((matrix.data, (row_for_review[matrix.row], matrix.col)), shape=shape)
        np.add.at(review_counts, row_for_review, 1)
        texts.clear()
        targets.clear()
        for i, pending in enumerate(levels):
            if pending is None:
                levels[i] = batch
                return
            batch = batch + pending
            levels[i] = None
        levels.append(batch)

    with raw.open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            raw_row = json.loads(line)
            event, _ = normalize_review(raw_row, *windows)
            if event is None or (before is not None and event[1] >= before):
                continue
            key = blake2b(repr(event).encode("utf-8"), digest_size=16).digest()
            if key in seen:
                continue
            seen.add(key)
            parent, _, _, _, rating = event
            targets.append(2 * ids.get(parent, len(ids)) + int(rating <= 2))
            texts.append(f"{text_field(raw_row, 'title')[:300]} {text_field(raw_row, 'text')[:1200]}")
            if len(texts) == 8000:
                flush()
            if n % 250_000 == 0:
                print(f"Scanned {n:,} reviews", flush=True)
    if texts:
        flush()
    if before is None and review_counts.sum() != read_json(prepared / "data_profile.json")["clean_reviews"]:
        raise ValueError("Review counts differ from pinned cleaning profile")
    with staged_output(output) as stage:
        save_npz(stage / "parent_terms.npz", sum(batch for batch in levels if batch is not None))
        np.save(stage / "review_counts.npy", review_counts)
        write_json(stage / "manifest.json", {"products_sha256": source["products_sha256"], "raw_sha256": source["raw_sha256"],
                   "before_ms": before, "review_count": int(review_counts.sum()),
                   "background_reviews": int(review_counts[-2:].sum()), "seconds": perf_counter() - start})


class Complaints:
    def __init__(self, path, data):
        self.manifest = read_json(path / "manifest.json")
        if self.manifest["products_sha256"] != data.manifest["products_sha256"]:
            raise ValueError("Review counters and study cohort differ")
        self.terms = load_npz(path / "parent_terms.npz")
        self.counts = np.load(path / "review_counts.npy", allow_pickle=False)
        self.data = data
        reviews = [documents(rows, stars)[1] for rows, stars in zip(data.rows, data.ratings, strict=True)]
        self.lexical = lexicon(reviews)
        self.observed_terms = VECTORIZER.transform(text for product in reviews for text in product)

    def features(self, fit, targets):
        if np.intersect1d(fit, targets).size:
            raise ValueError("Complaint features must exclude scored products")
        # The background row is the aggregate for parents outside the locked cohort.
        train = np.r_[fit, len(self.data.ids)] * 2
        word_counts = np.array([np.asarray(self.terms[train+label].sum(axis=0)).ravel() for label in (0, 1)]) + 1
        prior = np.array([self.counts[train+label].sum() for label in (0, 1)]) + 1
        log_odds = np.diff(np.log(word_counts / word_counts.sum(axis=1, keepdims=True)), axis=0).ravel()
        p = expit(self.observed_terms[review_indices(targets)] @ log_odds + np.log(prior[1] / prior[0])).reshape(-1, 10)
        stars = self.data.ratings[targets]
        hidden = np.where(stars >= 4, p, 0.)
        return np.column_stack((p.max(1), p.mean(1), np.sort(p, axis=1)[:, -2:].mean(1), p[:, -3:].mean(1),
                                hidden.max(1), (hidden > .5).sum(1), (p - (stars <= 2)).mean(1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/Appliances.jsonl")
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--config", type=Path, default=ROOT / "config.appliances.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--before", help="Exclusive UTC cutoff in ISO format")
    args = parser.parse_args()
    prepare(args.raw, args.prepared, load_config(args.config), args.out.resolve(), utc_ms(args.before) if args.before else None)
