import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from core.semantic_matcher import embed_text, normalize_text
from database.models import DocumentChunk
from knowledge.bm25 import rank_bm25, tokenize_lexical
from knowledge.embeddings import compute_embedding


def _vector_rank(
    query_vec: np.ndarray,
    chunks: List[DocumentChunk],
    top_k: int,
) -> List[Tuple[int, float]]:
    if not chunks:
        return []

    target_dim = len(query_vec)
    rows: List[List[float]] = []
    for c in chunks:
        vec = c.embedding_vector
        if not vec or len(vec) != target_dim:
            vec = compute_embedding(c.sanitized_text)
        rows.append(vec)

    q_mat = np.array([query_vec], dtype=np.float32)
    mat = np.array(rows, dtype=np.float32)

    try:
        import faiss

        index = faiss.IndexFlatIP(target_dim)
        index.add(mat)
        k = min(top_k, len(chunks))
        scores, indices = index.search(q_mat, k)
        return [
            (int(idx), float(score))
            for idx, score in zip(indices[0], scores[0])
            if idx >= 0
        ]
    except ImportError:
        sims = np.dot(mat, query_vec)
        ranked = sorted(
            [(i, float(sims[i])) for i in range(len(chunks))],
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_k]


def _extract_metadata_filters(query: str) -> Tuple[Optional[int], Optional[str]]:
    q_low = (query or "").lower()
    page_m = re.search(r"\bpage\s*(?:no\.?|number)?\s*(\d+)\b", q_low)
    req_page = int(page_m.group(1)) if page_m else None

    chap_m = re.search(r"\b(?:chapter|section|unit|module|part)\s+([0-9ivx]+(?:\.[0-9]+)*)\b", q_low)
    req_section = chap_m.group(0).lower() if chap_m else None
    return req_page, req_section


def hybrid_retrieve_chunks(
    query: str,
    chunks: List[DocumentChunk],
    *,
    top_k: int = 5,
    initial_candidates: int = 16,
    history_texts: Optional[List[str]] = None,
    rrf_k: int = 60,
) -> List[Tuple[DocumentChunk, float]]:
    """
    Hybrid RAG retrieval combining FAISS dense vector similarity and BM25+ lexical search
    via Reciprocal Rank Fusion (RRF), followed by metadata/phrase/context reranking.
    """
    if not chunks:
        return []

    k_pool = min(max(initial_candidates, top_k * 2), len(chunks))
    q_norm = normalize_text(query)
    q_vec = embed_text(q_norm)
    corpus_texts = [c.sanitized_text or "" for c in chunks]

    vec_ranked = _vector_rank(q_vec, chunks, top_k=k_pool)
    bm25_ranked = rank_bm25(query, corpus_texts, top_k=k_pool)

    # Reciprocal Rank Fusion
    rrf_scores: Dict[int, float] = {}
    vec_sim_map: Dict[int, float] = {idx: s for idx, s in vec_ranked}
    bm25_map: Dict[int, float] = {idx: s for idx, s in bm25_ranked}

    for rank, (idx, _) in enumerate(vec_ranked, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (rrf_k + rank))
    for rank, (idx, score) in enumerate(bm25_ranked, start=1):
        if score > 0.0 or idx not in rrf_scores:
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (rrf_k + rank))

    # Lightweight metadata & phrase reranking
    req_page, req_section = _extract_metadata_filters(query)
    q_tokens = set(tokenize_lexical(query))
    hist_tokens: set = set()
    if history_texts:
        hist_tokens = set(tokenize_lexical(" ".join(history_texts[-2:])))

    reranked: List[Tuple[int, float]] = []
    for idx, base_rrf in rrf_scores.items():
        chunk = chunks[idx]
        text_low = normalize_text(chunk.sanitized_text or "")
        boost = 0.0

        # Metadata filters (page number / chapter or section heading)
        if req_page is not None and chunk.page_number == req_page:
            boost += 0.08
        if req_section and req_section in text_low:
            boost += 0.08

        # Exact normalized phrase or multi-token coverage
        if len(q_norm) >= 6 and q_norm in text_low:
            boost += 0.04
        if q_tokens:
            c_tokens = set(tokenize_lexical(text_low))
            overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            boost += 0.025 * overlap
            if hist_tokens:
                hist_overlap = len(hist_tokens & c_tokens) / max(1, len(hist_tokens))
                boost += 0.01 * hist_overlap

        # Preserve slight tie-break affinity for raw vector similarity & BM25 magnitude
        vec_tie = max(0.0, vec_sim_map.get(idx, 0.0)) * 0.005
        bm25_tie = min(1.0, bm25_map.get(idx, 0.0) / 10.0) * 0.005
        reranked.append((idx, base_rrf + boost + vec_tie + bm25_tie))

    reranked.sort(key=lambda x: x[1], reverse=True)
    return [(chunks[idx], float(score)) for idx, score in reranked[:top_k]]


def search_chunks_faiss(
    query: str,
    chunks: List[DocumentChunk],
    *,
    top_k: int = 5,
    history_texts: Optional[List[str]] = None,
) -> List[Tuple[DocumentChunk, float]]:
    """Backward-compatible wrapper now powered by Hybrid Vector+BM25+RRF retrieval."""
    return hybrid_retrieve_chunks(
        query,
        chunks,
        top_k=top_k,
        history_texts=history_texts,
    )
