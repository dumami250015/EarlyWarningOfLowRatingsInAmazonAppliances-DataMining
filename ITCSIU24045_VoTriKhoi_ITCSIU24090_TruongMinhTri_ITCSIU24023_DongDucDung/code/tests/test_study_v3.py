"""Regression checks for parent exclusion, lexicon counts, and policy semantics."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from study_complaints import Complaints, lexicon
from study_v3 import policy_rows


class StudyV3Tests(unittest.TestCase):
    def test_lexicon_counts_distinct_reviews(self):
        x = lexicon([["leak, leak, leak", "It leaks after two months", "Stopped working"]])
        self.assertEqual(x.tolist(), [[1, 1, 2, 0, 0]])

    def test_complaint_model_excludes_heldout_word_counts(self):
        complaints = Complaints.__new__(Complaints)
        complaints.data = SimpleNamespace(ids=["A", "B"], ratings=np.tile([4]*10, (2,1)))
        terms = np.array([[8,1],[1,7],[4,4],[4,4],[3,3],[3,3]])
        complaints.terms, complaints.counts = csr_matrix(terms), np.ones(6, dtype=int)
        complaints.observed_terms = csr_matrix(np.tile([0.,1.], (20,1)))
        before = complaints.features(np.array([0]), np.array([1]))
        terms[2:4] = [[1000,0],[0,1000]]
        complaints.terms = csr_matrix(terms)
        np.testing.assert_array_equal(before, complaints.features(np.array([0]), np.array([1])))
        with self.assertRaisesRegex(ValueError, "exclude"):
            complaints.features(np.array([0]), np.array([0]))

    def test_cost_threshold_is_learned_from_train_only(self):
        y = np.array([0, 1, 0, 1])
        score = np.array([.1,.45,.25,.8])
        a, calibrated = policy_rows(y, y, score, score, 1)
        b, _ = policy_rows(1-y, y, score, score, 1)
        self.assertEqual([r["threshold"] for r in a], [r["threshold"] for r in b])
        self.assertEqual(a[2]["cost"], 0)
        self.assertTrue(np.all((calibrated > 0) & (calibrated < 1)))
