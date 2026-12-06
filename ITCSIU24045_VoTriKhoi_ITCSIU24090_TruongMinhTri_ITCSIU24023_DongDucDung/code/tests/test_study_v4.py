"""Regression tests for label maturity and capacity-limited review."""
import unittest

import numpy as np

from study_model import Predictor
from study_v4 import calibration, choose_weight, january, partition, top_budget


class StudyV4Tests(unittest.TestCase):
    def test_split_respects_observation_and_label_boundaries(self):
        validation, origin, stop = (january(y) for y in (2019, 2020, 2022))
        starts = np.array([validation-2, validation-1, validation, origin-1, origin, stop-1, stop])
        ends = np.array([validation-1, validation, origin-1, origin, origin+1, stop, stop+1])
        fit, cal, test = partition(starts, ends, 2020, 2022)
        self.assertEqual(fit.tolist(), [0])
        self.assertEqual(cal.tolist(), [2])
        self.assertEqual(test.tolist(), [4, 5])

    def test_weight_uses_label_order_and_prefers_smaller_tie(self):
        y = np.array([0, 1, 0, 1])
        scores = np.array([.1, .9, .2, .8])
        self.assertEqual(choose_weight(y, scores, scores)[0], 0.)
        self.assertGreater(choose_weight(y, 1 - scores, scores)[0], .5)

    def test_sigmoid_preserves_ranking_or_uses_constant_prior(self):
        y = np.array([0, 1, 0, 1])
        scores = np.array([.1, .9, .2, .8])
        predictions, slope, _ = calibration(y,scores,np.sort(scores))
        self.assertGreater(slope, 0)
        self.assertTrue(np.all(np.diff(predictions) >= 0))
        probabilities, slope, _ = calibration(y,1-scores,scores)
        self.assertEqual(slope, 0)
        np.testing.assert_array_equal(probabilities, np.full(4,.5))

    def test_budget_ties_are_resolved_by_id(self):
        self.assertEqual(top_budget(np.array([.6,.6,.5]), np.array(["B","A","C"])).tolist(), [False,True,False])

    def test_queue_applies_threshold_capacity_and_stable_ties(self):
        model = Predictor.__new__(Predictor)
        model.model = "log_text"
        model.meta = {"thresholds": {"log_text": {"cost": .3}}}
        model.score = lambda row: row
        batch = [("B", .4), ("A", .4), ("C", .1)]
        ranked = model.queue(batch, 1)
        self.assertEqual([r["parent_asin"] for r in ranked["items"]], ["A","B","C"])
        self.assertEqual([r["selected"] for r in ranked["items"]], [True,False,False])
        self.assertEqual(model.queue(batch, 3, "cost")["selected"], 2)
        self.assertEqual(model.queue(batch, 0)["selected"], 0)
        with self.assertRaisesRegex(ValueError,"Duplicate parent_asin"):
            model.queue(batch + [batch[0]], 2)
        with self.assertRaisesRegex(ValueError,"nonnegative"):
            model.queue(batch, -1)
