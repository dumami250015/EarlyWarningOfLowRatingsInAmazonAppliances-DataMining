import gzip
import sqlite3
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from config import parse_json, utc_ms
from data_io import (
    LABELS, SCHEMA, ProductHistory, ProductSample, clean_id, iso_ms, read_products,
    sha256_file, source_settings, valid_rating, write_json, write_products,
)

CREATE = """
CREATE TABLE reviews (
    parent_asin TEXT NOT NULL, timestamp_ms INTEGER NOT NULL,
    asin TEXT NOT NULL, user_id TEXT NOT NULL,
    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    PRIMARY KEY (parent_asin, timestamp_ms, asin, user_id, rating)
) WITHOUT ROWID
"""
INSERT = """
INSERT INTO reviews VALUES (?, ?, ?, ?, ?)
ON CONFLICT(parent_asin,timestamp_ms,asin,user_id,rating) DO NOTHING
"""
QUERY = """
SELECT parent_asin,timestamp_ms,rating FROM reviews
ORDER BY parent_asin,timestamp_ms,asin,user_id,rating
"""
REVIEW_COUNTS = ("raw_rows", "invalid_json", "missing_id", "invalid_rating", "invalid_timestamp",
                 "duplicates_removed", "clean_reviews")
TIME_COUNTS = ("missing_timestamp_field", "invalid_timestamp_type", "timestamp_out_of_range")
GROUP_COUNTS = ("products_total", "products_under_15", "products_tied_timestamp", "products_used",
                "normal_count", "risk_count")
BINS = ("1–4", "5–9", "10–14", "15–29", "30+")


def normalize_review(raw, field, multiplier, lower, upper):
    try:
        pid, asin, uid = (clean_id(raw.get(key)) for key in ("parent_asin", "asin", "user_id"))
    except ValueError:
        return None, "missing_id"
    rating = raw.get("rating")
    if not valid_rating(rating):
        return None, "invalid_rating"
    if field not in raw:
        return None, "missing_timestamp_field"
    time = raw[field]
    if type(time) is not int:
        return None, "invalid_timestamp_type"
    time *= multiplier
    if not lower <= time < upper:
        return None, "timestamp_out_of_range"
    return (pid, time, asin, uid, int(rating)), None


def _fingerprint(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _insert(db, batch, counts):
    before = db.total_changes
    with db:
        db.executemany(INSERT, batch)
    delta = db.total_changes - before
    counts["clean_reviews"] += delta
    counts["duplicates_removed"] += len(batch) - delta
    batch.clear()


def _ingest(db, raw_path, config, counts, examples, on_review=None):
    name = raw_path.name.lower()
    if not name.endswith((".jsonl", ".jsonl.gz")):
        raise ValueError(f"{raw_path}: expected .jsonl or .jsonl.gz")
    opener = gzip.open if name.endswith(".gz") else open
    field = config["timestamp_field"]
    multiplier = 1000 if config["timestamp_unit"] == "s" else 1
    lower = utc_ms(config["timestamp_min_utc"])
    upper = utc_ms(config["timestamp_max_exclusive_utc"])
    batch = []
    checkpoint = 0
    with opener(raw_path, "rb") as source:
        for line_no, line in enumerate(source, 1):
            counts["raw_rows"] += 1
            try:
                raw = parse_json(line.decode("utf-8-sig" if line_no == 1 else "utf-8"))
                if type(raw) is not dict:
                    raise ValueError("Review must be a JSON object")
            except (ValueError, RecursionError):
                normalized, reason = None, "invalid_json"
            else:
                if "timestamp" in raw and "sort_timestamp" in raw:
                    counts["both_timestamp_fields"] += 1
                    if type(raw["timestamp"]) is int and type(raw["sort_timestamp"]) is int:
                        counts["comparable_timestamp_pairs"] += 1
                        counts["unequal_timestamp_pairs"] += raw["timestamp"] != raw["sort_timestamp"]
                normalized, reason = normalize_review(raw, field, multiplier, lower, upper)
            if reason is not None:
                counts[reason] += 1
                if reason in TIME_COUNTS:
                    counts["invalid_timestamp"] += 1
                rows = examples.setdefault(reason, [])
                if len(rows) < 5:
                    rows.append(line_no)
                continue
            batch.append(normalized)
            if on_review is not None:
                on_review(normalized, raw)
            if len(batch) >= config["sqlite_batch_size"]:
                _insert(db, batch, counts)
                if line_no // 250_000 > checkpoint:
                    checkpoint = line_no // 250_000
                    print(f"Read {line_no:,} source rows", file=sys.stderr, flush=True)
    if batch:
        _insert(db, batch, counts)


def group_to_sample(pid, window, count):
    if count < 15:
        return None, "products_under_15"
    if any(a[0] == b[0] for a, b in zip(window, window[1:])):
        return None, "products_tied_timestamp"
    history = ProductHistory(tuple(rating for _, rating in window[:10]),
                             tuple(time for time, _ in window[:10]))
    future = sum(rating <= 2 for _, rating in window[10:15])
    return ProductSample(pid, history, future, LABELS[future >= 2]), "products_used"


def _groups(db, counts, bins, future_bins, spans, time_range, dates):
    for pid, entries in groupby(db.execute(QUERY), key=lambda row: row[0]):
        counts["products_total"] += 1
        window = []
        count = 0
        for _, time, rating in entries:
            count += 1
            time_range[0] = time if time_range[0] is None else min(time_range[0], time)
            time_range[1] = time if time_range[1] is None else max(time_range[1], time)
            if count <= 16:
                window.append((time, rating))
        index = sum(count >= edge for edge in (5, 10, 15, 30))
        bins[BINS[index]] += 1
        counts["products_between_10_and_14"] += 10 <= count < 15
        sample, result = group_to_sample(pid, window, count)
        counts[result] += 1
        if sample is not None:
            counts["risk_count" if sample.label == "RISK" else "normal_count"] += 1
            future_bins[str(sample.future_low_count)] += 1
            spans.append((window[9][0] - window[0][0]) / 86_400_000)
            dates.writerow((sample.parent_asin, window[9][0], window[14][0]))
            yield sample


def _check_counts(counts, bins, future_bins):
    if counts["raw_rows"] != sum(counts[key] for key in REVIEW_COUNTS[1:]):
        raise RuntimeError("Review counts do not reconcile")
    if counts["invalid_timestamp"] != sum(counts[key] for key in TIME_COUNTS):
        raise RuntimeError("Timestamp counts do not reconcile")
    if counts["products_total"] != sum(counts[key] for key in GROUP_COUNTS[1:4]):
        raise RuntimeError("Product counts do not reconcile")
    if counts["products_used"] != counts["risk_count"] + counts["normal_count"]:
        raise RuntimeError("Label counts do not reconcile")
    if sum(bins.values()) != counts["products_total"] or sum(future_bins.values()) != counts["products_used"]:
        raise RuntimeError("Histograms do not reconcile")
    if sum(future_bins[str(i)] for i in range(2, 6)) != counts["risk_count"]:
        raise RuntimeError("Future rating counts and RISK labels do not reconcile")


def _plot(stage, name, labels, values, title, xlabel, percentages=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, ax = plt.subplots(figsize=(7.4, 3.55), layout="constrained")
    bars = ax.bar(labels, values, color=["#17695c", "#b6553f"] if percentages else "#17695c", width=0.62)
    total = sum(values)
    notes = [f"{value:,}" + (f" ({value / total:.1%})" if percentages and total else "") for value in values]
    ax.bar_label(bars, labels=notes, padding=4, fontsize=9)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set(xlabel=xlabel, ylabel="Parent products", ylim=(0, max(1, max(values) * 1.2)))
    ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(stage / name, dpi=160)
    plt.close(figure)


def prepare(raw_path, out_dir, config, source_url=None):
    import csv
    import re
    import numpy as np

    initial = _fingerprint(raw_path)
    raw_sha = sha256_file(raw_path)
    if initial != _fingerprint(raw_path):
        raise ValueError(f"{raw_path}: source changed while hashing")
    counts = Counter(dict.fromkeys(REVIEW_COUNTS + TIME_COUNTS + GROUP_COUNTS +
                                  ("both_timestamp_fields", "comparable_timestamp_pairs",
                                   "unequal_timestamp_pairs", "products_between_10_and_14"), 0))
    bins = dict.fromkeys(BINS, 0)
    future_bins = dict.fromkeys(map(str, range(6)), 0)
    examples, spans, time_range = {}, [], [None, None]
    products = out_dir / "products.csv.gz"
    with TemporaryDirectory(prefix=".sqlite-", dir=out_dir.parent) as temp:
        db = sqlite3.connect(Path(temp) / "reviews.sqlite")
        try:
            # The database is disposable; only validated CSV and JSON are published.
            db.execute("PRAGMA journal_mode=MEMORY")
            db.execute("PRAGMA synchronous=OFF")
            db.execute("PRAGMA cache_size=-65536")
            db.execute(CREATE)
            _ingest(db, raw_path, config, counts, examples)
            if initial != _fingerprint(raw_path):
                raise ValueError(f"{raw_path}: source changed while processing")
            if not counts["clean_reviews"]:
                raise ValueError(f"No clean reviews: {dict(counts)}")
            query_plan = [row[-1] for row in db.execute("EXPLAIN QUERY PLAN " + QUERY)]
            with (out_dir / "product_dates.csv").open("w", encoding="utf-8", newline="") as output:
                dates = csv.writer(output, lineterminator="\n")
                dates.writerow(("parent_asin", "t10_ms", "t15_ms"))
                write_products(products, _groups(db, counts, bins, future_bins, spans, time_range, dates))
        finally:
            db.close()
    _check_counts(counts, bins, future_bins)
    if len(read_products(products, allow_empty=True)) != counts["products_used"]:
        raise RuntimeError("Written product table does not match audited counts")
    attained = counts["products_used"] + counts["products_tied_timestamp"]
    digest = sha256_file(products)
    revision = re.search(r"/resolve/([a-f0-9]{40})/", source_url or "")
    manifest = {
        "schema_version": SCHEMA, "product_schema_version": SCHEMA, "products_file": products.name,
        "products_sha256": digest, "raw_file": raw_path.name, "raw_bytes": initial[0],
        "raw_sha256": raw_sha, "source_url": source_url, "revision": revision.group(1) if revision else None,
        "source_config": source_settings(config), "sample_rule": [10, 5, 2],
    }
    write_json(out_dir / "source_manifest.json", manifest)
    profile = {
        **manifest, **counts, "status": "ok" if counts["products_used"] else "no_eligible_products",
        "products_columns": 5, "reviews_per_product_bins": bins, "future_low_count_bins": future_bins,
        "example_invalid_line_numbers": examples, "clean_timestamp_range_utc": list(map(iso_ms, time_range)),
        "tie_rate_among_products_with_15_reviews": counts["products_tied_timestamp"] / attained if attained else None,
        "risk_rate_among_eligible": counts["risk_count"] / counts["products_used"] if counts["products_used"] else None,
        "span_days_percentiles": dict(zip(("p10", "p50", "p90", "p99"), map(float, np.percentile(spans, [10, 50, 90, 99])))) if spans else {},
        "sqlite_query_plan": query_plan,
    }
    write_json(out_dir / "data_profile.json", profile)
    _plot(out_dir, "reviews_per_product.png", list(bins), list(bins.values()),
          "Review histories by product", "Clean reviews per parent product")
    _plot(out_dir, "label_distribution.png", list(LABELS), [counts["normal_count"], counts["risk_count"]],
          "Outcome frequency in eligible products", "Outcome in the next five reviews", percentages=True)
    return profile
