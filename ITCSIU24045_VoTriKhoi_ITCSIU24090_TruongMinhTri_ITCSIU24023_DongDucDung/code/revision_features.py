"""Fold-local feature builders for the review-context and sequence ablations."""
from collections import defaultdict
from math import ceil

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from revision_data import DAY


def timed_sequence(sample):
    times, ratings = sample.history.timestamps_ms, sample.history.ratings
    return tuple(f"{ratings[i]}{'S' if times[i] - times[i - 1] <= 7 * DAY else 'L'}" for i in range(5, 10))


def occurrences(sequence):
    """Project each prefix to its next contiguous position, retaining match endpoints."""
    matches = defaultdict(list)
    for begin in range(len(sequence) - 1):
        prefix = (sequence[begin],)
        for end in range(begin + 1, min(begin + 3, len(sequence))):
            prefix += (sequence[end],)
            matches[prefix].append(end + 1)
    return matches


class SequenceFeatures:
    def __init__(self, samples):
        matches = [occurrences(timed_sequence(sample)) for sample in samples]
        self.patterns = sorted({key for row in matches for key in row})
        positions = {pattern: i for i, pattern in enumerate(self.patterns)}
        self.counts = np.zeros((len(samples), len(self.patterns)), dtype=np.uint8)
        self.latest = np.zeros_like(self.counts)
        for row, info in enumerate(matches):
            for pattern, endpoints in info.items():
                position = positions[pattern]
                self.counts[row, position] = len(endpoints)
                self.latest[row, position] = endpoints[-1]

    def fit_transform(self, train, test, y):
        present = self.counts[train] > 0
        support = present.sum(axis=0)
        eligible = np.flatnonzero(support >= ceil(.01 * len(train)))
        positive = y[train] == 1
        info = mutual_info_classif(present[:, eligible], y[train], discrete_features=True, random_state=42)
        ranks = np.argsort(-info, kind="stable")[:12]
        selected = eligible[ranks]
        rows = []
        for index, gain in zip(selected, info[ranks], strict=True):
            positive_count = int(present[positive, index].sum())
            support_count = int(support[index])
            conditional = positive_count / support_count
            rows.append({"pattern": " ".join(self.patterns[index]), "support_count": support_count,
                         "support": support_count / len(train), "risk_given_pattern": conditional,
                         "lift": conditional / positive.mean(), "mutual_info": float(gain),
                         "risk_support": positive_count / positive.sum(),
                         "normal_support": (support_count - positive_count) / (~positive).sum()})

        def transform(ids):
            return np.column_stack((self.counts[np.ix_(ids, selected)], self.latest[np.ix_(ids, selected)]))

        return transform(train), transform(test), rows


def text_counts(documents):
    vectorizer = HashingVectorizer(n_features=2**16, norm=None, alternate_sign=False, ngram_range=(1, 2),
                                   stop_words="english", strip_accents="unicode", dtype=np.float32)
    return vectorizer.transform(documents)


def fit_text(counts, labels):
    transformer = TfidfTransformer(sublinear_tf=True)
    x_train = transformer.fit_transform(counts)
    model = LogisticRegression(C=2, solver="liblinear", random_state=42).fit(x_train, labels)
    return transformer, model


def text_scores(counts, y, train, test):
    transformer, model = fit_text(counts[train], y[train])
    return model.predict_proba(transformer.transform(counts[test]))[:, 1]


def stacked_text(documents, y, train, test, seed):
    result = np.empty(len(train))
    splitter = StratifiedKFold(3, shuffle=True, random_state=seed)
    for fit, val in splitter.split(train, y[train]):
        result[val] = text_scores(documents, y, train[fit], train[val])
    return result, text_scores(documents, y, train, test)
