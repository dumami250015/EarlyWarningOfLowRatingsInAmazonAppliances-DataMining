"""Recover decision-time context and separate diagnostic outcomes from the pinned raw file."""
import argparse
from collections import Counter
from contextlib import closing
import gzip
from itertools import groupby, islice, pairwise
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from config import load_config
from data_io import read_json, read_products, sha256_file, staged_output, validate_history, write_csv, write_json
from features import base_features, BASE_FEATURE_NAMES
from preparation import CREATE, _ingest, group_to_sample

ROOT = Path(__file__).resolve().parent
DAY = 86_400_000
HISTORY_NAMES = (
    "rating_sd", "one_star_count", "recent3_mean", "recent5_mean", "recent3_low", "recent5_low",
    "rating_slope", "longest_low_run", "reviews_since_low", "log_span", "median_gap",
    "last_gap", "min_gap", "gap_cv",
)
CONTEXT_NAMES = (
    "variant_count", "top_variant_share", "reviewer_count", "verified_share", "verified_known_share",
    "body_length_mean", "low_body_length_mean", "title_length_mean",
)


def history_features(history):
    ratings = np.asarray(history.ratings)
    gaps = np.diff(history.timestamps_ms) / DAY
    low = ratings <= 2
    low_positions = np.flatnonzero(low)
    longest = max((sum(1 for _ in flags) for is_low, flags in groupby(low) if is_low), default=0)
    centered = np.arange(10) - 4.5
    return (
        ratings.std(), (ratings == 1).sum(), ratings[-3:].mean(), ratings[-5:].mean(), low[-3:].sum(),
        low[-5:].sum(), centered @ ratings / (centered @ centered), longest,
        9 - low_positions[-1] if len(low_positions) else 10, np.log1p(gaps.sum()),
        np.median(gaps), gaps[-1], gaps.min(), gaps.std() / gaps.mean(),
    )


def text_field(raw, key):
    value = raw.get(key)
    return value if isinstance(value, str) else ""


def history_context(first_ten, review_fields):
    verified, titles, bodies = zip(*review_fields, strict=True)
    variants = Counter(row[1] for row in first_ten)
    low_lengths = [len(body) for row, body in zip(first_ten, bodies, strict=True) if row[3] <= 2]
    context = (
        len(variants), max(variants.values()) / 10, len({row[2] for row in first_ten}),
        sum(value is True for value in verified) / 10, sum(type(value) is bool for value in verified) / 10,
        np.log1p([len(body) for body in bodies]).mean(),
        np.log1p(low_lengths).mean() if low_lengths else 0.0,
        np.log1p([len(title) for title in titles]).mean(),
    )
    document = "\n".join(f"{title[:400]} {body[:2000]}" for title, body in zip(titles, bodies, strict=True))
    return context, document


def prepare_revision(raw, prepared, config, output):
    manifest = read_json(prepared / "source_manifest.json")
    raw_hash = sha256_file(raw)
    if raw_hash != manifest["raw_sha256"]:
        raise ValueError("Raw data does not match the pinned source")
    products_file = prepared / "products.csv.gz"
    products_hash = sha256_file(products_file)
    if products_hash != manifest["products_sha256"]:
        raise ValueError("Prepared data does not match the pinned source")
    products = {sample.parent_asin: sample for sample in read_products(products_file)}
    historical_keys = {(pid, time) for pid, sample in products.items() for time in sample.history.timestamps_ms}
    retained = {}

    def observe(event, fields):
        pid, time, _, _, rating = event
        if (pid, time) in historical_keys:
            retained.setdefault(event, (fields.get("verified_purchase"), text_field(fields, "title"),
                                       text_field(fields, "text")))

    with staged_output(output) as stage, TemporaryDirectory(dir=stage.parent) as temp:
        with closing(sqlite3.connect(Path(temp) / "revision.sqlite")) as db:
            db.execute("PRAGMA journal_mode=MEMORY")
            db.execute("PRAGMA synchronous=OFF")
            db.execute(CREATE)
            counts = Counter()
            _ingest(db, raw, config, counts, {}, on_review=observe)
            corpus_end, = db.execute("SELECT MAX(timestamp_ms) FROM reviews").fetchone()
            annual = db.execute("""
                SELECT strftime('%Y', timestamp_ms / 1000, 'unixepoch'), rating, COUNT(*)
                FROM reviews GROUP BY 1, 2 ORDER BY 1, 2
            """).fetchall()
            cursor = db.execute("""
                SELECT parent_asin,timestamp_ms,asin,user_id,rating FROM reviews
                ORDER BY parent_asin,timestamp_ms,asin,user_id,rating
            """)
            numeric, outcomes, censored = [], [], []
            with gzip.open(stage / "history_text.jsonl.gz", "wt", encoding="utf-8") as docs:
                for pid, group in groupby(cursor, key=lambda row: row[0]):
                    if pid not in products:
                        first = list(islice(group, 15))
                        if not 10 <= len(first) < 15 or any(a[1] == b[1] for a, b in pairwise(first[:11])):
                            continue
                        history = validate_history([row[4] for row in first[:10]], [row[1] for row in first[:10]])
                        censored.append((pid, *base_features(history), *history_features(history)))
                        continue
                    first = list(islice(group, 21))
                    source_rows = [row[1:] for row in first]
                    recovered, _ = group_to_sample(pid, [(row[0], row[3]) for row in source_rows[:16]], len(first))
                    if recovered != products[pid]:
                        raise ValueError(f"Re-extracted history or outcome disagrees for {pid}")
                    context, document = history_context(source_rows[:10], [retained[row] for row in first[:10]])
                    history = recovered.history
                    numeric.append((pid, *history_features(history), *context))
                    docs.write(json.dumps([pid, document], ensure_ascii=False) + "\n")
                    t10, t15 = first[9][1], first[14][1]
                    tied20 = any(a[1] == b[1] for a, b in pairwise(first[:21]))
                    low20 = sum(row[4] <= 2 for row in first[10:20]) if len(first) >= 20 and not tied20 else None
                    end180 = t10 + 180 * DAY
                    future = (row for row in first[10:] if row[1] <= end180)
                    low180 = sum(row[4] <= 2 for row in future)
                    if len(first) == 21 and first[-1][1] <= end180 and low180 < 2:
                        low180 += sum(row[4] <= 2 for row in group if row[1] <= end180)
                    outcomes.append((pid, t10, t15, "" if low20 is None else int(low20 >= 3),
                                     int(low180 >= 2) if end180 <= corpus_end else ""))
            if {row[0] for row in numeric} != products.keys() or len(retained) != 10 * len(products):
                raise ValueError("Recovered historical rows do not match the eligible population")
            profile = read_json(prepared / "data_profile.json")
            if any(counts[key] != profile[key] for key in ("raw_rows", "clean_reviews", "duplicates_removed")):
                raise ValueError("Raw accounting differs from the original audit")
            write_csv(stage / "history_context.csv", ("parent_asin", *HISTORY_NAMES, *CONTEXT_NAMES),
                      (dict(zip(("parent_asin", *HISTORY_NAMES, *CONTEXT_NAMES), row, strict=True)) for row in numeric))
            fields = ("parent_asin", "t10_ms", "t15_ms", "risk_10", "risk_180")
            write_csv(stage / "outcomes.csv", fields, (dict(zip(fields, row, strict=True)) for row in outcomes))
            fields = ("parent_asin", *BASE_FEATURE_NAMES, *HISTORY_NAMES)
            write_csv(stage / "unlabeled.csv", fields, (dict(zip(fields, row, strict=True)) for row in censored))
            write_json(stage / "profile.json", {"source_sha256": raw_hash, "products_sha256": products_hash,
                                               "n_labeled": len(numeric), "n_unlabeled": len(censored),
                                               "clean_reviews_by_year_and_rating": annual,
                                               "corpus_end_ms": corpus_end})
    print(f"Published revision data to {output}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=ROOT / "data/raw/Appliances.jsonl")
    cli.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    cli.add_argument("--config", type=Path, default=ROOT / "config.appliances.json")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    prepare_revision(args.raw.resolve(), args.prepared.resolve(), load_config(args.config), args.out.resolve())
