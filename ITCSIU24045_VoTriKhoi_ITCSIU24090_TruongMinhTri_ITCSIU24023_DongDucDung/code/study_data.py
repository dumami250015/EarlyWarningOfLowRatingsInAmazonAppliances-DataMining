"""Extract structured review text and partial outcomes from the pinned Appliances corpus."""
import argparse
from collections import Counter
from contextlib import closing
import gzip
from itertools import groupby
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from config import load_config
from data_io import read_json, read_products, sha256_file, staged_output, write_json
from preparation import CREATE, _ingest
from revision_data import text_field
from revision_experiment import ROOT, csv_out, read_rows

META_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Appliances.jsonl.gz"
META_SHA256 = "5a94cffb9ec3be23e42b99643fcab5f48160b3c7a53835451c4457aadcdf9365"


def fetch_meta(path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        with urlopen(META_URL, timeout=90) as response, staged.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        with gzip.open(staged, "rt", encoding="utf-8") as stream:
            if "parent_asin" not in json.loads(next(stream)):
                raise ValueError("Unexpected metadata schema")
        staged.rename(path)


def metadata(path, eligible):
    if path is None:
        return {}
    result = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            pid = row.get("parent_asin")
            if pid not in eligible:
                continue
            categories = row.get("categories") or []
            subcategory = categories[-1] if categories and isinstance(categories[-1], str) else ""
            details = row.get("details") or {}
            brand = details.get("Brand") if isinstance(details, dict) else None
            store = row.get("store") or brand or ""
            fields = (store, subcategory or row.get("main_category") or "", row.get("title") or "")
            result.setdefault(pid, tuple(str(value) for value in fields))
    return result


def extract(raw, prepared, revision, config, output, meta):
    products_path = prepared / "products.csv.gz"
    products = read_products(products_path)
    manifest = read_json(prepared / "source_manifest.json")
    if sha256_file(raw) != manifest["raw_sha256"] or sha256_file(products_path) != manifest["products_sha256"]:
        raise ValueError("The source or product table differs from the pinned manifest")
    existing = read_json(revision / "profile.json")
    if (existing["products_sha256"] != manifest["products_sha256"]
            or existing["source_sha256"] != manifest["raw_sha256"]):
        raise ValueError("Revision workspace uses different labeled products or raw reviews")
    histories = {sample.parent_asin: dict(zip(sample.history.timestamps_ms, sample.history.ratings, strict=True))
                 for sample in products}
    unlabeled = {row["parent_asin"] for row in read_rows(revision / "unlabeled.csv")}
    payload = {pid: {} for pid in histories}

    def observe(event, fields):
        pid, time, asin, _, rating = event
        if pid in histories and time in histories[pid]:
            if rating != histories[pid][time]:
                raise ValueError("Raw review rating disagrees with the locked history")
            payload[pid].setdefault(time, (text_field(fields, "title")[:300], text_field(fields, "text")[:1200],
                                           fields.get("verified_purchase") is True, asin))

    catalog = metadata(meta, histories)
    with staged_output(output) as stage, TemporaryDirectory(dir=stage.parent) as temp:
        with closing(sqlite3.connect(Path(temp) / "study.sqlite")) as db:
            db.execute("PRAGMA synchronous=OFF")
            db.execute("PRAGMA journal_mode=MEMORY")
            db.execute(CREATE)
            _ingest(db, raw, config, Counter(), {}, on_review=observe)
            outcome_rows = []
            cursor = db.execute("SELECT parent_asin,timestamp_ms,rating FROM reviews ORDER BY parent_asin,timestamp_ms,asin,user_id,rating")
            for pid, items in groupby(cursor, key=lambda row: row[0]):
                if pid in unlabeled:
                    rows = list(items)
                    later = rows[10:]
                    if later:
                        outcome_rows.append({"parent_asin": pid, "observed": len(later),
                                             "low": sum(row[2] <= 2 for row in later), "end_ms": later[-1][1]})
            csv_out(stage / "partial_outcomes.csv", outcome_rows)
        with gzip.open(stage / "reviews.jsonl.gz", "wt", encoding="utf-8") as stream:
            for sample in products:
                pid = sample.parent_asin
                time = sample.history.timestamps_ms
                if set(payload[pid]) != set(time):
                    raise ValueError(f"Missing historical rows for {pid}")
                fields = [payload[pid][t] for t in time]
                # Only a same-variant flag leaves this step, not the series of variant IDs.
                reviews = [[title, body, verified, i > 0 and variant == fields[i - 1][3]]
                           for i, (title, body, verified, variant) in enumerate(fields)]
                stream.write(json.dumps([pid, reviews, catalog.get(pid, ("", "", ""))], ensure_ascii=False) + "\n")
        write_json(stage / "manifest.json", {
            "products_sha256": manifest["products_sha256"], "raw_sha256": manifest["raw_sha256"],
            "metadata_url": META_URL if meta is not None else None,
            "metadata_sha256": sha256_file(meta) if meta is not None else None,
            "catalog_matches": len(catalog), "partial_labels": len(outcome_rows),
        })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=ROOT / "data/raw/Appliances.jsonl")
    cli.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    cli.add_argument("--revision", type=Path, default=ROOT / "data/revision_workspace")
    cli.add_argument("--config", type=Path, default=ROOT / "config.appliances.json")
    cli.add_argument("--metadata", type=Path)
    cli.add_argument("--download-metadata", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    meta = args.metadata
    if args.download_metadata:
        meta = meta or ROOT / "data/raw/meta_Appliances.jsonl.gz"
        fetch_meta(meta)
    extract(args.raw, args.prepared, args.revision, load_config(args.config), args.out.resolve(), meta)
