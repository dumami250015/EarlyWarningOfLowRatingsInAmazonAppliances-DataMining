import unittest

import numpy as np

from study_experiment import alert_row, binomial_score, budgets, cost_threshold, logistic
from study_features import aggregate_reviews, documents, encoded_catalog
from study_weka import tie_bounds


class StudyTests(unittest.TestCase):
    def test_text_views_follow_observation_window(self):
        rows = [(f"title{i}", f"body{i}") for i in range(10)]
        view, review = documents(rows, [5] * 8 + [1, 2])
        self.assertEqual(len(review), 10)
        self.assertEqual(view[1], "title8 body8 title9 body9")
        self.assertEqual(view[2], "title7 body7 title8 body8 title9 body9")
        self.assertNotIn("body", view[3])
        scores = np.arange(10, dtype=float) / 10
        grouped = aggregate_reviews(scores, np.array([[1, 5, 5, 5, 5, 5, 5, 5, 5, 5]]))
        np.testing.assert_allclose(grouped[0], [.9, .45, .85, .8, 0])

    def test_metadata_encoding_ignores_held_out_labels(self):
        catalog = np.array([["x", "a"], ["x", "b"], ["y", "a"], ["z", "c"]])
        fit, test = np.array([0, 1, 2]), np.array([3])
        left = encoded_catalog(catalog, np.array([1, 0, 1, 1]), fit, test)
        right = encoded_catalog(catalog, np.array([1, 0, 1, 0]), fit, test)
        np.testing.assert_allclose(left, right)
        np.testing.assert_allclose(left, [[2/3, 2/3]])

    def test_weighted_count_and_tied_threshold(self):
        x = np.arange(12, dtype=float).reshape(-1, 2)
        y = np.array([0, 1, 1, 3, 4, 5])
        result = binomial_score(logistic(.5), x, y, np.full(6, 5), x)
        self.assertTrue(np.all(np.diff(result) > 0))
        truth = np.array([0, 1, 1, 0])
        scores = np.array([.9, .5, .5, .1])
        threshold = cost_threshold(truth, scores, 3)
        self.assertEqual(threshold, .5)
        self.assertEqual(alert_row(truth, scores >= threshold, 3)["recall"], 1.0)

    def test_equal_score_bounds_and_stable_budget(self):
        truth = np.array([0, 1, 1, 0])
        p = np.full(4, .5)
        lower, upper = tie_bounds(truth, p)
        self.assertLess(lower, .6)
        self.assertEqual(upper, 1.0)
        self.assertEqual(next(budgets(truth, p, np.array(["d", "a", "b", "c"]), (25,)))["precision"], 1.0)
