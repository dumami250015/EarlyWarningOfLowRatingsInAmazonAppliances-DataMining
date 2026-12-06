"""Training-only text, metadata, and sequence transformations for the follow-up study."""
from collections import Counter
from dataclasses import dataclass
import gzip
import json
import re

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from data_io import read_json, read_products, sha256_file
from features import BASE_FEATURE_NAMES, make_matrix
from revision_data import CONTEXT_NAMES, HISTORY_NAMES, DAY
from revision_experiment import read_rows
from revision_features import occurrences

NAMES = (*BASE_FEATURE_NAMES, *HISTORY_NAMES, *CONTEXT_NAMES)
TEXT_NAMES = ("all", "low", "recent", "titles", "char", "review_max", "review_mean", "review_top2",
              "review_recent", "review_low_max")
GROUPS = {
    "dispersion": ("rating_sd", "one_star_count"),
    "recency": ("recent3_mean", "recent5_mean", "recent3_low", "recent5_low", "rating_slope",
                "longest_low_run", "reviews_since_low"),
    "gaps": ("log_span", "median_gap", "last_gap", "min_gap", "gap_cv"),
    "variant": ("variant_count", "top_variant_share"),
    "reviewer": ("reviewer_count",),
    "verified": ("verified_share", "verified_known_share"),
    "length": ("body_length_mean", "low_body_length_mean", "title_length_mean"),
}
TOKENIZE = HashingVectorizer(n_features=2**15, alternate_sign=False, norm=None, ngram_range=(1, 2),
                            strip_accents="unicode", stop_words="english", dtype=np.float32)
CHAR = HashingVectorizer(n_features=2**15, alternate_sign=False, norm=None, analyzer="char_wb", ngram_range=(3, 4),
                        strip_accents="unicode", dtype=np.float32)
TEXT_GRID = ((.5, 3), (2.0, 3), (2.0, 10))
WORD = re.compile(r"\b[a-z]{3,}\b")


def documents(records, ratings):
    titles = [row[0] for row in records]
    reviews = [f"{title} {row[1]}" for title, row in zip(titles, records, strict=True)]
    return (" ".join(reviews), " ".join(text for text, star in zip(reviews, ratings, strict=True) if star <= 2),
            " ".join(reviews[-3:]), " ".join(titles)), reviews


def text_matrices(docs, reviews):
    return [TOKENIZE.transform(column) for column in zip(*docs, strict=True)] + [
        CHAR.transform(row[2] for row in docs),
        TOKENIZE.transform(text for product in reviews for text in product),
    ]


@dataclass
class Study:
    samples: list
    ids: np.ndarray
    y: np.ndarray
    counts: np.ndarray
    context: np.ndarray
    text: list
    ratings: np.ndarray
    rows: list
    catalog: np.ndarray
    documents: list
    outcomes: list
    partial: np.ndarray
    partial_counts: np.ndarray
    partial_exposure: np.ndarray
    manifest: dict

    @property
    def base(self):
        return self.context[:, :6]


def load_study(prepared, revision, workspace):
    products = prepared / "products.csv.gz"
    manifest = read_json(workspace / "manifest.json")
    if sha256_file(products) != manifest["products_sha256"]:
        raise ValueError("Study workspace does not match the prepared products")
    profile = read_json(revision / "profile.json")
    if (profile["products_sha256"] != manifest["products_sha256"]
            or profile["source_sha256"] != manifest["raw_sha256"]):
        raise ValueError("Numeric and text workspaces use different source provenance")
    samples = read_products(products)
    ids = [sample.parent_asin for sample in samples]
    numeric = read_rows(revision / "history_context.csv")
    outcomes = read_rows(revision / "outcomes.csv")
    with gzip.open(workspace / "reviews.jsonl.gz", "rt", encoding="utf-8") as stream:
        raw = [json.loads(line) for line in stream]
    if any(ids != values for values in ([r["parent_asin"] for r in numeric], [r["parent_asin"] for r in outcomes],
                                        [r[0] for r in raw])):
        raise ValueError("Mismatched study product order")
    base = make_matrix(sample.history for sample in samples)
    extended = np.array([[float(row[name]) for name in (*HISTORY_NAMES, *CONTEXT_NAMES)] for row in numeric])
    if not np.isfinite(extended).all():
        raise ValueError("Numeric context contains nonfinite values")
    ratings = np.array([sample.history.ratings for sample in samples])
    text_rows = [r[1] for r in raw]
    for sample, outcome, reviews in zip(samples, outcomes, text_rows, strict=True):
        decision, label_time = int(outcome["t10_ms"]), int(outcome["t15_ms"])
        if decision != sample.history.timestamps_ms[-1] or label_time <= decision:
            raise ValueError(f"Outcome chronology differs from history for {sample.parent_asin}")
        if len(reviews) != 10 or any(len(r) != 4 or not all(isinstance(s, str) for s in r[:2]) for r in reviews):
            raise ValueError(f"Malformed text history for {sample.parent_asin}")
    docs, reviews = zip(*(documents(row, stars) for row, stars in zip(text_rows, ratings, strict=True)), strict=True)
    partial_rows = read_rows(workspace / "partial_outcomes.csv")
    partial = {row["parent_asin"]: row for row in partial_rows}
    unresolved = read_rows(revision / "unlabeled.csv")
    unresolved_ids = {row["parent_asin"] for row in unresolved}
    if (len(partial) != len(partial_rows) or len(unresolved_ids) != len(unresolved) or set(ids) & unresolved_ids
            or not partial.keys() <= unresolved_ids):
        raise ValueError("Partial outcome parent IDs are inconsistent")
    if any(not 0 <= int(r["low"]) <= int(r["observed"]) <= 4 or int(r["observed"]) < 1 for r in partial_rows):
        raise ValueError("Partial label counts are inconsistent")
    part = [(row, partial[row["parent_asin"]]) for row in unresolved if row["parent_asin"] in partial]
    return Study(samples, np.array(ids), np.array([s.label == "RISK" for s in samples], dtype=int),
                 np.array([s.future_low_count for s in samples]), np.column_stack((base, extended)),
                 text_matrices(docs, reviews), ratings, text_rows, np.array([r[2] for r in raw]), list(docs),
                 outcomes, np.array([[float(row[name]) for name in BASE_FEATURE_NAMES] for row, _ in part]),
                 np.array([int(row["low"]) for _, row in part]), np.array([int(row["observed"]) for _, row in part]),
                 manifest)


def fit_channel(x, y, c, min_df, review=False):
    present = np.bincount(x.indices, minlength=x.shape[1]) >= min_df
    if not present.any():
        # Keep a zero column so the fitted intercept can represent an empty channel.
        present[0] = True
    transform = TfidfTransformer(sublinear_tf=True).fit(x[:, present])
    if review:
        model = SGDClassifier(loss="log_loss", alpha=.0001, max_iter=18, tol=1e-3, random_state=42)
    else:
        model = LogisticRegression(C=c, solver="liblinear", random_state=42)
    model.fit(transform.transform(x[:, present]), y)
    return present, transform, model


def text_predict(fitted, x):
    columns, transform, model = fitted
    return model.predict_proba(transform.transform(x[:, columns]))[:, 1]


def review_indices(products):
    return (products[:, None] * 10 + np.arange(10)).ravel()


def aggregate_reviews(scores, ratings):
    values = scores.reshape(-1, 10)
    return np.column_stack((values.max(1), values.mean(1), np.sort(values, axis=1)[:, -2:].mean(1),
                            values[:, -3:].mean(1), np.where(ratings <= 2, values, 0).max(1)))


def choose_text(data, indices, seed):
    a, b = next(StratifiedKFold(3, shuffle=True, random_state=seed).split(indices, data.y[indices]))
    train, test = indices[a], indices[b]
    matrix = data.text[0]
    return max(TEXT_GRID, key=lambda p: average_precision_score(
        data.y[test], text_predict(fit_channel(matrix[train], data.y[train], *p), matrix[test])))


def fit_stack(data, ids, options):
    c, min_df = options
    models = [fit_channel(matrix[ids], data.y[ids], c, min_df) for matrix in data.text[:-1]]
    models.append(fit_channel(data.text[-1][review_indices(ids)], np.repeat(data.y[ids], 10), c, min_df, review=True))
    return models


def stack_predict(models, matrices, ids, ratings):
    scores = [text_predict(model, matrix[ids]) for model, matrix in zip(models[:-1], matrices[:-1], strict=True)]
    local = text_predict(models[-1], matrices[-1][review_indices(ids)])
    return np.column_stack((*scores, aggregate_reviews(local, ratings[ids])))


def crossfit_text(data, train, test, seed, split_pairs=None):
    out = np.empty((len(train), len(TEXT_NAMES)))
    if split_pairs is None:
        split_pairs = list(StratifiedKFold(2, shuffle=True, random_state=seed).split(train, data.y[train]))
    for a, b in split_pairs:
        # The score and its C/min_df choice both exclude the target product.
        fit, val = train[a], train[b]
        options = choose_text(data, fit, seed)
        out[b] = stack_predict(fit_stack(data, fit, options), data.text, val, data.ratings)
    options = choose_text(data, train, seed)
    models = fit_stack(data, train, options)
    return out, stack_predict(models, data.text, test, data.ratings), options


def encoded_catalog(catalog, y, train, test):
    columns = []
    prior = y[train].mean()
    for values in catalog[:, :2].T:
        count = Counter(values[train])
        pos = Counter(values[train][y[train] == 1])
        columns.append([(pos[value] + 20 * prior) / (count[value] + 20) for value in values[test]])
    return np.array(columns).T


def catalog_oof(data, train, test, pairs):
    result = np.empty((len(train), 2))
    for a, b in pairs:
        result[b] = encoded_catalog(data.catalog, data.y, train[a], train[b])
    return result, encoded_catalog(data.catalog, data.y, train, test)


def rich_events(sample, rows):
    time, stars = sample.history.timestamps_ms, sample.history.ratings
    return tuple(f"{stars[i]}{'S' if time[i] - time[i-1] <= 7*DAY else 'L'}"
                 f"{'V' if rows[i][2] else 'U'}{'A' if rows[i][3] else 'B'}" for i in range(5, 10))


def rich_patterns(data, train, test):
    train_matches = [occurrences(rich_events(data.samples[i], data.rows[i])) for i in train]
    total = Counter(key for row in train_matches for key in row)
    positives = Counter(key for row, y in zip(train_matches, data.y[train], strict=True) if y for key in row)
    baseline = data.y[train].mean()
    kept = []
    for key, support in total.items():
        share, rate = support / len(train), positives[key] / support
        lift = rate / baseline
        if share >= .01 and not (share > .4 and .8 <= lift <= 1.25):
            kept.append((key, share, rate, lift))
    kept.sort(key=lambda row: (-abs(row[2] - baseline) * np.sqrt(row[1]), row[0]))
    kept = kept[:12]
    test_matches = [occurrences(rich_events(data.samples[i], data.rows[i])) for i in test]
    matrices = [np.array([[len(row.get(key, ())) for key, *_ in kept] for row in matches])
                for matches in (train_matches, test_matches)]
    return *matrices, [{"pattern": " ".join(key), "support": share, "risk_given_pattern": rate, "lift": lift}
                       for key, share, rate, lift in kept]


def vocabulary_explanation(data, train):
    # Interpret a separate training-only vocabulary model. Do not decode hashed buckets as words.
    vectorizer = TfidfVectorizer(min_df=40, max_features=10000, ngram_range=(1, 2), stop_words="english",
                                 tokenizer=WORD.findall, token_pattern=None)
    counts = vectorizer.fit_transform(data.documents[i][0] for i in train)
    model = LogisticRegression(C=1, solver="liblinear").fit(counts, data.y[train])
    words, weights = vectorizer.get_feature_names_out(), model.coef_[0]
    order = np.argsort(weights)
    indices = np.r_[order[:12], order[-12:][::-1]]
    return [{"term": words[i], "coefficient": float(weights[i])} for i in indices]
