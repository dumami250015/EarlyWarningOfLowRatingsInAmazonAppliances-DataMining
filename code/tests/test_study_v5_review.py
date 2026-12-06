import unittest
from unittest.mock import patch

import numpy as np

from study_v5_review import TEXT_PER_REVIEW, balanced_tokens, embedding_scores


class ReviewEvidenceTests(unittest.TestCase):
    def test_review_token_quota_retains_title_and_body(self):
        self.assertEqual(balanced_tokens([10, 11, 12, 13], [1, 2, 3, 4, 5]), [10, 11, 1, 2, 3, 4])
        self.assertEqual(balanced_tokens([10, 11, 12, 13], [1]), [10, 11, 1, 12, 13])
        self.assertEqual(len(balanced_tokens([], list(range(20)))), TEXT_PER_REVIEW)
        self.assertEqual(balanced_tokens([], []), [])

    def test_embedding_stack_excludes_each_scored_parent_from_its_fitter(self):
        vectors = np.arange(12).reshape(-1, 1)
        target = np.array([0, 1] * 6)
        train, test = np.arange(10), np.arange(10, 12)

        def inspect_fitter(y, fitted, evaluated):
            self.assertFalse(set(fitted.ravel()) & set(evaluated.ravel()))
            self.assertEqual(y.tolist(), target[fitted.ravel()].tolist())
            return evaluated.ravel() / 12

        with patch("study_v5_review.probability", side_effect=inspect_fitter) as fitter:
            train_scores, test_scores = embedding_scores(vectors, target, train, test)
        self.assertEqual(fitter.call_count, 3)
        np.testing.assert_allclose(train_scores, train / 12)
        np.testing.assert_allclose(test_scores, test / 12)
