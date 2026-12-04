import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name("config.json")
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def parse_json(value):
    return json.loads(value, object_pairs_hook=unique_keys, parse_constant=reject_constant)


def utc_ms(value):
    if type(value) is not str or not value.endswith("Z"):
        raise ValueError("Expected a UTC timestamp ending in Z")
    delta = datetime.fromisoformat(value[:-1] + "+00:00") - EPOCH
    if delta.microseconds % 1000:
        raise ValueError("UTC bounds must have at most millisecond precision")
    return (delta.days * 86400 + delta.seconds) * 1000 + delta.microseconds // 1000


def config_fingerprint(config):
    value = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def validate_config(config):
    reference = parse_json(DEFAULT_PATH.read_text(encoding="utf-8-sig"))
    if type(config) is not dict or config.keys() != reference.keys():
        raise ValueError("Configuration keys do not match config.json")
    for name, expected in reference.items():
        value = config[name]
        if type(expected) is dict:
            if type(value) is not dict or value.keys() != expected.keys():
                raise ValueError(f"Invalid keys in configuration section {name}")
            for key, sample in expected.items():
                actual = value[key]
                numeric = type(sample) is float
                valid = type(actual) in (int, float) if numeric else type(actual) is type(sample)
                if not valid:
                    raise ValueError(f"Invalid type for {name}.{key}")
                if type(actual) is float and not math.isfinite(actual):
                    raise ValueError(f"Non-finite value for {name}.{key}")
        elif type(expected) is float:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Expected a finite number for {name}")
        elif type(value) is not type(expected):
            raise ValueError(f"Invalid type for {name}")
    for key, value in {"history_count": 10, "future_count": 5, "risk_min_low_count": 2, "folds": 10}.items():
        if config[key] != value:
            raise ValueError(f"{key} must be {value} for this schema")
    prefix = config["prefixspan"]
    if (prefix["min_length"], prefix["max_length"]) != (2, 3) or not 0 < prefix["min_support"] <= 1:
        raise ValueError("PrefixSpan requires lengths 2–3 and support in (0, 1]")
    if config["timestamp_field"] not in {"timestamp", "sort_timestamp"} or config["timestamp_unit"] not in {"s", "ms"}:
        raise ValueError("Invalid source timestamp field or unit")
    if utc_ms(config["timestamp_min_utc"]) >= utc_ms(config["timestamp_max_exclusive_utc"]):
        raise ValueError("Timestamp minimum must precede maximum")
    if not 0 <= config["risk_threshold"] <= 1 or not 0 <= config["split_seed"] < 2**32:
        raise ValueError("Invalid risk threshold or split seed")
    if config["sqlite_batch_size"] < 1 or not config["weka"]["max_heap_size"]:
        raise ValueError("Invalid SQLite batch size or Weka heap size")
    cat = config["catboost"]
    xgb = config["xgboost"]
    if (cat["task_type"], cat["loss_function"], xgb["device"], xgb["objective"]) != ("CPU", "Logloss", "cpu", "binary:logistic"):
        raise ValueError("This experiment requires CPU binary classifiers")
    if min(cat["iterations"], cat["depth"], cat["thread_count"], xgb["n_estimators"], xgb["max_depth"], xgb["n_jobs"]) < 1:
        raise ValueError("Model iterations, depth and thread counts must be positive")
    if not 0 < cat["learning_rate"] <= 1 or not 0 < xgb["learning_rate"] <= 1:
        raise ValueError("Learning rates must be in (0, 1]")
    config_fingerprint(config)
    return config


def load_config(path=None):
    target = path or DEFAULT_PATH
    try:
        return validate_config(parse_json(target.read_text(encoding="utf-8-sig")))
    except ValueError as error:
        raise ValueError(f"{target}: {error}") from error
