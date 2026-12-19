"""Fast BM25+ lexical retriever for English, Hindi (Devanagari), and Hinglish document chunks."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Sequence, Tuple

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "and", "or",
    "this", "that", "these", "those", "it", "its", "what", "which", "who",
    "whom", "whose", "how", "when", "where", "why", "do", "does", "did",
    "can", "could", "should", "would", "will", "please", "tell", "me",
}


def tokenize_lexical(text: str) -> List[str]:
    tokens = re.findall(r"[\w\u0900-\u097F]+", (text or "").lower())
    filtered = [t for t in tokens if t not in _STOPWORDS and len(t) >= 2 or t.isdigit()]
    return filtered or tokens


def score_bm25_plus(
    query: str,
    corpus_texts: Sequence[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
    delta: float = 0.5,
) -> List[float]:
    """Compute BM25+ lexical scores aligned by index with corpus_texts."""
    n_docs = len(corpus_texts)
    if n_docs == 0:
        return []

    q_tokens = tokenize_lexical(query)
    if not q_tokens:
        return [0.0] * n_docs

    doc_tokens_list = [tokenize_lexical(t) for t in corpus_texts]
    doc_lens = [len(dt) for dt in doc_tokens_list]
    avgdl = sum(doc_lens) / max(1, n_docs)

    df: Counter[str] = Counter()
    tf_list: List[Counter[str]] = []
    unique_q = list(dict.fromkeys(q_tokens))

    for dt in doc_tokens_list:
        c = Counter(dt)
        tf_list.append(c)
        for term in unique_q:
            if c.get(term, 0) > 0:
                df[term] += 1

    scores = [0.0] * n_docs
    for term in unique_q:
        n_q = df.get(term, 0)
        if n_q == 0:
            continue
        idf = math.log((n_docs + 1.0) / (n_q + 0.5))
        if idf <= 0.0:
            idf = 0.05
        for idx, c in enumerate(tf_list):
            tf = c.get(term, 0)
            if tf <= 0:
                continue
            dl = doc_lens[idx]
            norm_len = 1.0 - b + b * (dl / max(1.0, avgdl))
            tf_component = ((tf * (k1 + 1.0)) / (tf + k1 * norm_len)) + delta
            scores[idx] += idf * tf_component

    return scores


def rank_bm25(query: str, corpus_texts: Sequence[str], top_k: int = 15) -> List[Tuple[int, float]]:
    scores = score_bm25_plus(query, corpus_texts)
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]
