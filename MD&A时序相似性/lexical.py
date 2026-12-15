"""Full-report lexical cosine and exact shingle Jaccard."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from math import log, sqrt
import logging

import jieba

from corpus import FEATURE, WINDOW, WORD

jieba.setLogLevel(logging.ERROR)
SHINGLE_LENGTH = 5
WEIGHTS = {}


def term_counts(text):
    return Counter(word for word in jieba.cut(text, HMM=False) if WORD.search(word))


def terms_present(text):
    return set(term_counts(text))


def shingles(text):
    result = set()
    for sentence in WINDOW.split(text):
        tokens = FEATURE.findall(sentence)
        result.update(tuple(tokens[i:i + SHINGLE_LENGTH]) for i in range(len(tokens) - SHINGLE_LENGTH + 1))
    return result


def idf_squared(df, size):
    return {term: (1.0 + log((1 + size) / (1 + count))) ** 2 for term, count in df.items()}


def vector_magnitude(counts, weights, default):
    return sqrt(sum(n * n * weights.get(term, default) for term, n in counts.items()))


def cosine(a, b, weights, default, norm_a, norm_b):
    if not norm_a or not norm_b:
        raise ValueError("TF-IDF vector is empty")
    shorter, other = (a, b) if len(a) <= len(b) else (b, a)
    product = sum(n * other[term] * weights.get(term, default) for term, n in shorter.items() if term in other)
    return max(0.0, min(1.0, product / (norm_a * norm_b)))


def pair_terms(p_counts, c_counts, p_shingles, c_shingles, weights, default, p_norm, c_norm):
    common = len(p_shingles & c_shingles)
    combined = len(p_shingles) + len(c_shingles) - common
    score = cosine(p_counts, c_counts, weights, default, p_norm, c_norm)
    return {
        "tfidf_cosine": score,
        "shingle5_jaccard": common / combined if combined else float(p_counts == c_counts),
        "shingle5_shared": common,
        "shingle5_union": combined,
        "previous_term_count": sum(p_counts.values()),
        "current_term_count": sum(c_counts.values()),
    }


def score_texts(left, right, weights, default):
    a, b = term_counts(left), term_counts(right)
    return pair_terms(a, b, shingles(left), shingles(right), weights, default,
                      vector_magnitude(a, weights, default), vector_magnitude(b, weights, default))


def set_weights(weights, default):
    global WEIGHTS, DEFAULT_WEIGHT
    WEIGHTS = weights
    DEFAULT_WEIGHT = default


def score_company(docs):
    prepared = {}
    for doc in docs:
        count = term_counts(doc.text)
        prepared[doc.year] = count, shingles(doc.text), vector_magnitude(count, WEIGHTS, DEFAULT_WEIGHT)
    scores = []
    for doc in docs:
        current = doc.year
        if current - 1 in prepared:
            a, x, n_a = prepared[current - 1]
            b, y, n_b = prepared[current]
            if not x or not y:
                raise ValueError(f"Empty shingle series for {doc.code!r} in {current}")
            scores.append(((doc.code, current), pair_terms(a, b, x, y, WEIGHTS, DEFAULT_WEIGHT, n_a, n_b)))
    return scores


def compute(docs, workers):
    """Freeze document frequency using only the 499 available 2022 MD&As."""
    reference = [doc.text for doc in docs if doc.year == 2022]
    if len(reference) != 499:
        raise ValueError("Unexpected IDF reference set")
    counts = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seen in pool.map(terms_present, reference, chunksize=3):
            counts.update(seen)
    weights = idf_squared(counts, len(reference))
    default = (1.0 + log(1 + len(reference))) ** 2
    print(f"TF-IDF reference {len(reference)} documents, {len(weights)} reference terms", flush=True)
    scores = {}
    cohorts = [list(group) for _, group in groupby(docs, key=lambda doc: doc.code)]
    with ProcessPoolExecutor(max_workers=workers, initializer=set_weights, initargs=(weights, default)) as pool:
        for i, company in enumerate(pool.map(score_company, cohorts, chunksize=3), 1):
            scores.update(company)
            if i % 100 == 0:
                print(f"Lexical methods completed {i}/500 companies", flush=True)
    return scores, weights, default
