import numpy as np

from data_io import LABELS
from prefixspan import contains_pattern, encode_ratings

BASE_FEATURE_NAMES = ("mean_rating", "low_ratio", "neutral_ratio", "high_ratio", "last_rating", "span_days")


def base_features(history):
    ratings, times = history.ratings, history.timestamps_ms
    return (sum(ratings) / 10, sum(r <= 2 for r in ratings) / 10, ratings.count(3) / 10,
            sum(r >= 4 for r in ratings) / 10, ratings[-1], (times[-1] - times[0]) / 86_400_000)


def make_matrix(histories):
    values = np.asarray([base_features(history) for history in histories], dtype=np.float64).reshape(-1, 6)
    if not np.isfinite(values).all() or not np.allclose(values[:, 1:4].sum(axis=1), 1):
        raise ValueError("Invalid base feature matrix")
    return values


def extend_matrix(base, sequences, patterns):
    vocabulary = patterns["patterns"]
    if len(base) != len(sequences):
        raise ValueError("Sequence count disagrees with feature row count")
    if not vocabulary:
        return base
    # Reuse pattern flags for reviews with identical histories, keeping all product rows.
    flags = {sequence: [contains_pattern(sequence, row["pattern"]) for row in vocabulary]
             for sequence in set(sequences)}
    extra = np.asarray([flags[sequence] for sequence in sequences], dtype=np.float64).reshape(len(sequences), -1)
    return np.column_stack((base, extra))


def feature_names(patterns=None):
    if patterns is None:
        return BASE_FEATURE_NAMES
    return BASE_FEATURE_NAMES + tuple(row["feature_name"] for row in patterns["patterns"])


def history_matrix(history, patterns=None):
    base = make_matrix([history])
    if patterns is None:
        return base
    return extend_matrix(base, [encode_ratings(history.ratings)], patterns)


def write_arff(path, names, values, labels=None):
    if values.ndim != 2 or values.shape[1] != len(names) or not np.isfinite(values).all():
        raise ValueError("Invalid ARFF feature matrix")
    if labels is not None and (len(labels) != len(values) or set(labels) - {0, 1}):
        raise ValueError("Invalid ARFF class labels")
    with path.open("w", encoding="ascii", newline="\n") as output:
        output.write("@RELATION appliance_review_risk\n\n")
        for name in names:
            output.write(f"@ATTRIBUTE {name} NUMERIC\n")
        output.write("@ATTRIBUTE class {NORMAL,RISK}\n\n@DATA\n")
        for index, row in enumerate(values):
            target = LABELS[labels[index]] if labels is not None else "?"
            output.write(",".join([*(repr(float(value)) for value in row), target]) + "\n")
