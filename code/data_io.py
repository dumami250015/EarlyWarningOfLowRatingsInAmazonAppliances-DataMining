import csv
import gzip
import hashlib
import io
import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from config import EPOCH, parse_json, utc_ms

PRODUCT_FIELDS = ("parent_asin", "history_ratings", "history_timestamps_ms", "future_low_count", "label")
LABELS = ("NORMAL", "RISK")
SCHEMA = 1
MIN_HISTORY_MS = utc_ms("1996-01-01T00:00:00Z")
_maximum = datetime.max.replace(tzinfo=EPOCH.tzinfo) - EPOCH
MAX_HISTORY_MS = (_maximum.days * 86400 + _maximum.seconds) * 1000 + _maximum.microseconds // 1000


@dataclass(frozen=True)
class ProductHistory:
    ratings: tuple
    timestamps_ms: tuple


@dataclass(frozen=True)
class ProductSample:
    parent_asin: str
    history: ProductHistory
    future_low_count: int
    label: str


def valid_rating(value):
    return type(value) in (int, float) and value in (1, 2, 3, 4, 5)


def clean_id(value):
    if type(value) is not str or not value.strip():
        raise ValueError("Expected a nonempty product or review ID")
    return value.strip()


def validate_history(ratings, timestamps):
    if type(ratings) not in (tuple, list) or len(ratings) != 10:
        raise ValueError("Expected exactly 10 historical ratings")
    if type(timestamps) not in (tuple, list) or len(timestamps) != 10:
        raise ValueError("Expected exactly 10 historical timestamps")
    if not all(valid_rating(value) for value in ratings):
        raise ValueError("Historical ratings must be numbers in {1,2,3,4,5}")
    if not all(type(value) is int and MIN_HISTORY_MS <= value <= MAX_HISTORY_MS for value in timestamps):
        raise ValueError("Historical timestamps must be UTC milliseconds")
    if any(a >= b for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("Historical timestamps must be strictly increasing")
    return ProductHistory(tuple(map(int, ratings)), tuple(timestamps))


def read_history(path):
    try:
        value = read_json(path)
        if type(value) is not dict or value.keys() != {"parent_asin", "history_ratings", "history_timestamps_ms"}:
            raise ValueError("Expected parent_asin, history_ratings and history_timestamps_ms")
        return clean_id(value["parent_asin"]), validate_history(value["history_ratings"], value["history_timestamps_ms"])
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def encode_history(product_id, history):
    return {"parent_asin": product_id, "history_ratings": list(history.ratings),
            "history_timestamps_ms": list(history.timestamps_ms)}


def read_json(path):
    return parse_json(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def sha256_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def iso_ms(value):
    return (EPOCH + timedelta(milliseconds=value)).isoformat(timespec="milliseconds")


def _read_text(path):
    if path.name.lower().endswith(".csv.gz"):
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"{path}: expected .csv or .csv.gz")
    return path.open(encoding="utf-8-sig", newline="")


def read_csv(path, fields=None):
    try:
        with _read_text(path) as source:
            reader = csv.DictReader(source, strict=True)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError("Missing or duplicate CSV headers")
            if fields is not None and tuple(reader.fieldnames) != tuple(fields):
                raise ValueError(f"Expected columns {', '.join(fields)}")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"Line {reader.line_num}: wrong column count")
                yield reader.line_num, row
    except (ValueError, csv.Error, UnicodeError) as error:
        raise ValueError(f"{path}: {error}") from error


def read_products(path, *, allow_empty=False):
    items = {}
    for number, row in read_csv(path, PRODUCT_FIELDS):
        try:
            pid = clean_id(row["parent_asin"])
            if pid in items:
                raise ValueError(f"Duplicate parent_asin: {pid}")
            history = validate_history(parse_json(row["history_ratings"]), parse_json(row["history_timestamps_ms"]))
            future = int(row["future_low_count"])
            if row["future_low_count"] != str(future) or not 0 <= future <= 5:
                raise ValueError("future_low_count must be in 0–5")
            label = row["label"]
            if label != LABELS[future >= 2]:
                raise ValueError("Label disagrees with future_low_count")
            items[pid] = ProductSample(pid, history, future, label)
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
    if not items and not allow_empty:
        raise ValueError(f"{path}: no eligible products")
    return sorted(items.values(), key=lambda item: item.parent_asin)


@contextmanager
def _write_text(path):
    if path.name.lower().endswith(".csv.gz"):
        with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as binary:
            with io.TextIOWrapper(binary, encoding="utf-8", newline="") as stream:
                yield stream
    else:
        with path.open("w", encoding="utf-8", newline="") as stream:
            yield stream


def write_csv(path, fields, rows):
    with _write_text(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_products(path, samples):
    def rows():
        for item in samples:
            yield {
                "parent_asin": item.parent_asin,
                "history_ratings": json.dumps(item.history.ratings, separators=(",", ":")),
                "history_timestamps_ms": json.dumps(item.history.timestamps_ms, separators=(",", ":")),
                "future_low_count": item.future_low_count,
                "label": item.label,
            }

    write_csv(path, PRODUCT_FIELDS, rows())


def product_digest(path, config=None):
    digest = sha256_file(path)
    manifest_path = path.with_name("source_manifest.json")
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        if manifest.get("products_file") == path.name:
            if manifest.get("products_sha256") != digest or manifest.get("product_schema_version") != SCHEMA:
                raise ValueError(f"{path}: product hash or schema disagrees with manifest")
            profile_path = path.with_name("data_profile.json")
            if profile_path.is_file() and read_json(profile_path).get("products_sha256") != digest:
                raise ValueError(f"{path}: product hash disagrees with data profile")
            if config is not None and manifest.get("source_config") != source_settings(config):
                raise ValueError(f"{path}: timestamp settings disagree with source manifest")
    return digest


def source_settings(config):
    keys = ("timestamp_field", "timestamp_unit", "timestamp_min_utc", "timestamp_max_exclusive_utc")
    return {key: config[key] for key in keys}


def path_component(root, value):
    relative = Path(value)
    target = (root / relative).resolve()
    if relative.is_absolute() or not target.is_relative_to(root.resolve()) or target == root.resolve():
        raise ValueError(f"Path outside the artifact directory: {value}")
    return target


@contextmanager
def staged_output(target):
    if target.exists():
        raise ValueError(f"Output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        yield stage
        if target.exists():
            raise ValueError(f"Output already exists: {target}")
        stage.rename(target)

