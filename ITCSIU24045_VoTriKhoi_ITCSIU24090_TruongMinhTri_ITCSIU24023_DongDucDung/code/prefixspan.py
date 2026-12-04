from decimal import ROUND_CEILING, Decimal

ALPHABET = "LMH"
SYMBOLS = {1: "L", 2: "L", 3: "M", 4: "H", 5: "H"}


def encode_ratings(ratings):
    return "".join(SYMBOLS[rating] for rating in ratings)


def minimum_count(min_support, n_train):
    return int((Decimal(str(min_support)) * n_train).to_integral_value(rounding=ROUND_CEILING))


def contains_pattern(sequence, pattern):
    start = 0
    for symbol in pattern:
        index = sequence.find(symbol, start)
        if index < 0:
            return False
        start = index + 1
    return True


def mine_patterns(sequences, min_support=0.05, min_length=2, max_length=3):
    if not sequences:
        raise ValueError("PrefixSpan needs at least one training sequence")
    if not 0 < min_support <= 1 or (min_length, max_length) != (2, 3):
        raise ValueError("Invalid PrefixSpan settings")
    n_train = len(sequences)
    required = minimum_count(min_support, n_train)
    selected = []

    def extend(prefix, projected):
        for symbol in ALPHABET:
            next_projection = []
            for sequence, start in projected:
                index = sequence.find(symbol, start)
                if index >= 0:
                    next_projection.append((sequence, index + 1))
            count = len(next_projection)
            if count < required:
                continue
            candidate = prefix + symbol
            if len(candidate) >= min_length:
                selected.append({"pattern": candidate, "feature_name": feature_name(candidate),
                                 "support_count": count, "support_ratio": count / n_train})
            if len(candidate) < max_length:
                extend(candidate, next_projection)

    extend("", [(sequence, 0) for sequence in sequences])
    selected.sort(key=lambda item: (len(item["pattern"]), item["pattern"]))
    return {"schema_version": 1, "n_train": n_train, "min_support": min_support,
            "min_length": min_length, "max_length": max_length, "patterns": selected}


def feature_name(pattern):
    return "pattern_" + "_".join(pattern)


def validate_patterns(document):
    from math import isclose

    n_train = document["n_train"]
    minimum = document["min_support"]
    if document["schema_version"] != 1 or type(n_train) is not int or n_train < 1 or not 0 < minimum <= 1:
        raise ValueError("Invalid PrefixSpan metadata")
    if (document["min_length"], document["max_length"]) != (2, 3):
        raise ValueError("Invalid PrefixSpan length range")
    required = minimum_count(minimum, n_train)
    previous = (0, "")
    for row in document["patterns"]:
        pattern = row["pattern"]
        key = (len(pattern), pattern)
        count = row["support_count"]
        if key <= previous or len(pattern) not in (2, 3) or set(pattern) - set(ALPHABET):
            raise ValueError("Invalid or unordered PrefixSpan pattern")
        if row["feature_name"] != feature_name(pattern) or type(count) is not int or not required <= count <= n_train:
            raise ValueError("Invalid name or count for PrefixSpan pattern")
        if not isclose(row["support_ratio"], count / n_train, abs_tol=1e-12):
            raise ValueError("Invalid PrefixSpan support ratio")
        previous = key
    return document
