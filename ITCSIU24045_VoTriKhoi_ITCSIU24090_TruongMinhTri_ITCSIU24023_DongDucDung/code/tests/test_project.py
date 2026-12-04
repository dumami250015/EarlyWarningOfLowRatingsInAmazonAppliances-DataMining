import gzip
import itertools
import sqlite3
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from config import config_fingerprint, load_config, parse_json, utc_ms, validate_config
from data_io import read_history, read_products, sha256_file, staged_output, write_products
from evaluation import classify_scores, compute_metrics
from features import base_features, extend_matrix
from models import _equal_headers
from prefixspan import contains_pattern, mine_patterns, validate_patterns
from preparation import CREATE, _ingest, group_to_sample, normalize_review

ROOT = Path(__file__).resolve().parents[1]


class ProjectTests(unittest.TestCase):
    def test_strict_config_and_fingerprint(self):
        config = load_config()
        self.assertEqual(config_fingerprint(config), config_fingerprint(dict(reversed(list(config.items())))))
        with self.assertRaises(ValueError):
            validate_config({**config, "folds": True})
        with self.assertRaises(ValueError):
            parse_json('{"seed":42,"seed":43}')
        with self.assertRaises(ValueError):
            parse_json('{"x":NaN}')

    def test_raw_rules(self):
        lower, upper = utc_ms("1996-01-01T00:00:00Z"), utc_ms("2024-01-01T00:00:00Z")
        base = {"parent_asin": "A ", "asin": "B", "user_id": "C", "rating": 5.0, "timestamp": lower}
        self.assertEqual(normalize_review(base, "timestamp", 1, lower, upper), (("A", lower, "B", "C", 5), None))
        for update, code in (({"user_id": 1}, "missing_id"), ({"rating": True}, "invalid_rating"),
                             ({"rating": 2.5}, "invalid_rating"), ({"rating": 10**400}, "invalid_rating"),
                             ({"timestamp": lower // 1000}, "timestamp_out_of_range"),
                             ({"timestamp": upper}, "timestamp_out_of_range"), ({"timestamp": False}, "invalid_timestamp_type")):
            with self.subTest(update=update):
                self.assertEqual(normalize_review(base | update, "timestamp", 1, lower, upper)[1], code)

    def test_raw_bad_lines_and_truncated_gzip(self):
        config = load_config()
        raw = b'\xef\xbb\xbf{"parent_asin":"A","asin":"B","user_id":"C","rating":5,"timestamp":1700000000000}\n'
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "test.jsonl.gz"
            destination.write_bytes(gzip.compress(raw + b'\xff\n{}\n{"foo":1,"foo":2}\n' + raw[3:]))
            db = sqlite3.connect(":memory:")
            try:
                db.execute(CREATE)
                counts = Counter()
                _ingest(db, destination, config, counts, {})
                self.assertEqual((counts["raw_rows"], counts["invalid_json"], counts["missing_id"],
                                  counts["duplicates_removed"], counts["clean_reviews"]), (5, 2, 1, 1, 1))
                destination.write_bytes(gzip.compress(raw)[:-3])
                with self.assertRaises(EOFError):
                    _ingest(db, destination, config, Counter(), {})
            finally:
                db.close()

    def test_sample_boundary_and_no_future_features(self):
        _, history = read_history(ROOT / "data" / "demo_history.json")
        window = list(zip(history.timestamps_ms, history.ratings))
        future = [(history.timestamps_ms[-1] + i, rating) for i, rating in enumerate([4, 2, 5, 1, 4], 1)]
        self.assertEqual(group_to_sample("A", window + future[:4], 14)[1], "products_under_15")
        before, _ = group_to_sample("A", window + future, 15)
        after, _ = group_to_sample("A", window + [(time, 4) if rating == 2 else (time, rating) for time, rating in future], 15)
        self.assertEqual((before.label, after.label), ("RISK", "NORMAL"))
        self.assertEqual(base_features(before.history), (3.9, .2, .1, .7, 1, 9.0))
        self.assertEqual(base_features(before.history), base_features(after.history))
        self.assertEqual(group_to_sample("A", window + future + [future[-1]], 16)[1], "products_tied_timestamp")

    def test_prefixspan_and_frozen_transform(self):
        sequences = ["HMLL", "LHL", "HHM", "HMLL"]
        result = validate_patterns(mine_patterns(sequences, min_support=.5))
        expected = Counter()
        for sequence in sequences:
            expected.update({"".join(chars) for n in (2, 3) for chars in itertools.combinations(sequence, n)})
        self.assertEqual({r["pattern"]: r["support_count"] for r in result["patterns"]},
                         {pattern: count for pattern, count in expected.items() if count >= 2})
        self.assertEqual(result, mine_patterns(sequences, min_support=.5))
        self.assertNotIn("LLL", [r["pattern"] for r in result["patterns"]])
        self.assertTrue(contains_pattern("HLHL", "HLL"))
        self.assertFalse(contains_pattern("HLM", "LL"))
        self.assertEqual(extend_matrix(np.ones((1, 6)), ("LLL",), result).shape[1], 6 + len(result["patterns"]))

    def test_metrics_and_header_semantics(self):
        self.assertEqual(classify_scores([.499, .5, .501], .5).tolist(), [0, 1, 1])
        result = compute_metrics([1, 1], [.4, .8], [0, 1])
        self.assertIsNone(result["ap_risk"])
        self.assertEqual((result["fn"], result["tp"]), (1, 1))

        class Header:
            def equal_headers(self, other):
                return other

        _equal_headers(Header(), None)
        with self.assertRaisesRegex(ValueError, "different types"):
            _equal_headers(Header(), "different types")

    def test_gzip_reproducibility_and_staging(self):
        _, history = read_history(ROOT / "data" / "demo_history.json")
        sample, _ = group_to_sample("A", list(zip(history.timestamps_ms, history.ratings)) +
                                    [(history.timestamps_ms[-1] + i, 1) for i in range(1, 6)], 15)
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            one, two = temp / "a.csv.gz", temp / "b.csv.gz"
            write_products(one, [sample])
            write_products(two, [sample])
            self.assertEqual(sha256_file(one), sha256_file(two))
            self.assertEqual(read_products(one), [sample])
            published = temp / "result"
            with self.assertRaises(RuntimeError):
                with staged_output(published) as stage:
                    (stage / "partial").touch()
                    raise RuntimeError("fake I/O error")
            self.assertFalse(published.exists())
            with staged_output(published) as stage:
                (stage / "valid").touch()
            with self.assertRaises(ValueError):
                with staged_output(published):
                    self.fail("Existing outputs must be preserved")


if __name__ == "__main__":
    unittest.main()
