from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from data_io import read_json, sha256_file
from study_model import FILES, STACK, recalibrate
from study_v5 import nested_oof, select_weight


class AnnualStudyTests(unittest.TestCase):
    def test_weight_selection_excludes_held_out_parent_from_full_fit(self):
        study = SimpleNamespace(y=np.tile([0, 1], 20))
        fit = np.arange(10, 40)
        seen = []

        def fold_scores(data, train, held, seed, names):
            self.assertFalse(np.intersect1d(train, held).size)
            self.assertEqual(set(train) | set(held), set(fit))
            self.assertEqual(names, ("base", "text"))
            seen.extend(held)
            return {k: .1 + .8 * data.y[held] for k in names}, 0.

        with patch("study_v5.scores_for", side_effect=fold_scores):
            scores, folds = nested_oof(study, fit, 42)
        self.assertCountEqual(seen, fit)
        self.assertCountEqual(np.unique(folds), range(1, 6))
        weight, curve = select_weight(study.y[fit], scores["base"], scores["text"])
        self.assertEqual(weight, 0)
        np.testing.assert_allclose(curve, 1)

    def test_recalibration_preserves_estimator_checksums_and_rejects_unmatured_label(self):
        rows = [{"history": [{"id": "a", "timestamp": 10}], "t15_ms": 13, "label": "NORMAL"},
                {"history": [{"id": "b", "timestamp": 11}], "t15_ms": 14, "label": "RISK"}]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original"
            original.mkdir()
            checksums = {}
            for name in (FILES["log_text"], STACK):
                binary = original / name
                binary.write_bytes(name.encode())
                checksums[name] = sha256_file(binary)
            (original / "metadata.json").write_text("{}", encoding="utf-8")
            with patch("study_model.Predictor") as model:
                model.return_value.meta = {"version": 2, "fit_t15_before_ms": 10, "checksums": checksums,
                                           "thresholds": {"log_text": {"cost": .25, "f2": .6}}}
                model.return_value.score_raw.side_effect = lambda h: (h[0]["id"], .2 if h[0]["id"] == "a" else .7)
                with self.assertRaisesRegex(ValueError, "mature"):
                    recalibrate(original, rows, 10, 13, root / "rejected")
                self.assertFalse((root / "rejected").exists())
                recalibrate(original, rows, 10, 14, root / "updated")
            meta = read_json(root / "updated/metadata.json")
            self.assertGreater(meta["sigmoid"]["slope"], 0)
            self.assertEqual(meta["validation_n"], 2)
            self.assertEqual(meta["checksums"], checksums)
            self.assertEqual(meta["thresholds"]["log_text"]["cost"], .25)
            for name, expected in checksums.items():
                self.assertEqual(sha256_file(root / "updated" / name), expected)

