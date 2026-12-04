from dataclasses import replace
import unittest

import numpy as np
from scipy.stats import betabinom

from data_io import ProductHistory, ProductSample
from revision_data import DAY, history_context, history_features
from revision_experiment import beta_risk, choose_threshold
from revision_features import SequenceFeatures, occurrences, timed_sequence
from revision_model import encode_input


class RevisionTests(unittest.TestCase):
    def test_future_mutation_does_not_change_history_features(self):
        history = ProductHistory((5, 5, 4, 5, 3, 5, 4, 2, 5, 1), tuple(DAY * i for i in range(10)))
        normal = ProductSample("test", history, 0, "NORMAL")
        risk = replace(normal, future_low_count=5, label="RISK")
        self.assertEqual(history_features(normal.history), history_features(risk.history))
        self.assertEqual(timed_sequence(normal), timed_sequence(risk))
        reviews = [{"parent_asin": "TEST", "asin": "variant", "user_id": f"user{i}", "rating": value,
                    "timestamp": 1700000000000 + i * DAY, "title": "example", "text": "example",
                    "verified_purchase": True, "helpful_vote": i}
                   for i, value in enumerate(history.ratings)]
        changed = [dict(row, helpful_vote=100000, average_rating=1, rating_number=200) for row in reviews]
        self.assertEqual(encode_input(reviews), encode_input(changed))
        with self.assertRaisesRegex(ValueError, "exactly ten"):
            encode_input(reviews + reviews[9:])

    def test_context_and_contiguous_pattern(self):
        original = [(i * DAY, "A" if i < 8 else "B", f"user{i}", 1 if i % 3 == 0 else 5) for i in range(10)]
        fields = [(i % 2 == 0, "title", "body") for i in range(10)]
        context, text = history_context(original, fields)
        self.assertEqual(context[:5], (2, .8, 10, .5, 1))
        self.assertEqual(text.count("title body"), 10)
        patterns = occurrences(("1S", "5S", "1S", "1S", "1S"))
        self.assertEqual(patterns[("1S", "1S")], [4, 5])
        self.assertEqual(patterns[("1S", "1S", "1S")], [5])

    def test_pattern_selection_is_unchanged_by_heldout_labels_and_history(self):
        base_time = 1700000000000
        products = [ProductSample(str(i), ProductHistory((i % 4 + 1,) * 10,
                                                          tuple(base_time + DAY * j for j in range(10))),
                                  2 * (i % 2), "RISK" if i % 2 else "NORMAL") for i in range(10)]
        train, test = np.arange(8), np.arange(8, 10)
        labels = np.arange(10) % 2
        changed = list(products)
        changed[8] = replace(products[8], history=replace(products[8].history, ratings=(5,) * 10))
        _, _, original = SequenceFeatures(products).fit_transform(train, test, labels)
        _, _, after = SequenceFeatures(changed).fit_transform(train, test, np.r_[labels[:8], 1 - labels[8:]])
        self.assertEqual(original, after)

    def test_posterior_predictive_and_threshold_ties(self):
        low = np.arange(11)
        np.testing.assert_allclose(beta_risk(low, .2, 5), betabinom.sf(1, 5, low + 1, 14 - low))
        labels, scores = np.array([0, 1, 1, 0]), np.array([.1, .2, .2, .9])
        self.assertEqual(choose_threshold(labels, scores, cost=True), .2)
        self.assertEqual(choose_threshold(labels, scores), .2)


if __name__ == "__main__":
    unittest.main()
