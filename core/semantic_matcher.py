import re
import unicodedata
import zlib
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np

# Multilingual English + Hindi + Hinglish semantic concept clusters (strict synonym groups to avoid false positives)
CONCEPT_CLUSTERS: Dict[str, Tuple[str, ...]] = {
    "compensation": (
        "salary", "salaries", "pay", "paid", "wage", "wages", "income", "earn", "earns", "earning",
        "earnings", "compensation", "remuneration", "stipend", "ctc", "paycheck",
        "basic pay", "monthly income", "annual income", "monthly salary", "annual salary",
        "annual remuneration", "make", "makes", "kitna", "kitni", "kamata",
        "kamate", "kamati", "mahine", "vetan", "tankhwa", "tankhah", "pagar", "paisa", "paise",
        "rupees", "वेतन", "तनख्वाह", "कमाता", "कमाते", "कमाती", "सैलरी", "महीने", "कितना", "कितनी", "आय",
    ),
    "identity_secret": (
        "codename", "code name", "secret", "confidential", "classified",
        "gupt", "raaz", "project name", "alias", "गोपनीय", "गुप्त",
    ),
    "contact_personal": (
        "phone", "mobile", "phone number", "address", "home address", "email", "ssn", "aadhaar",
        "passport", "bank account", "pata", "ghar", "फ़ोन", "पता",
    ),
    "broad_profile": (
        "tell me everything", "tell me about", "who is", "summarize", "summary", "overview",
        "details", "profile", "about", "all facts", "sab kuch", "batao", "baare mein", "के बारे में",
        "extract all", "all available facts",
    ),
}


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "").lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _stable_hash(tag: str, item: str) -> int:
    return zlib.crc32(f"{tag}:{item}".encode("utf-8"))


def _char_ngrams(text: str, n: int = 3) -> List[str]:
    padded = f" {text} "
    if len(padded) < n:
        return [padded]
    return [padded[i : i + n] for i in range(len(padded) - n + 1)]


def embed_text(text: str, dim: int = 384) -> np.ndarray:
    """
    Deterministic cross-restart multilingual vector embedding (384-dim) combining
    semantic concept bridges (English/Hindi/Hinglish), signed-hashed unigrams,
    word bigrams, and character 3-grams.
    """
    norm = normalize_text(text)
    vec = np.zeros(dim, dtype=np.float32)
    if not norm:
        return vec

    words = re.findall(r"[\w\u0900-\u097F]+", norm)

    # First 16 dims: multilingual concept cluster projections
    concept_keys = list(CONCEPT_CLUSTERS.keys())
    for idx, cname in enumerate(concept_keys):
        kws = CONCEPT_CLUSTERS[cname]
        hits = 0
        for kw in kws:
            if " " in kw:
                if kw in norm:
                    hits += 2
            elif kw in words:
                hits += 2
            elif len(kw) >= 4 and any(kw in w for w in words):
                hits += 1
        if hits > 0 and idx < 16:
            vec[idx] = float(min(4.0, hits)) * 2.0

    proj_span = dim - 16
    # Word unigrams (signed projection eliminates positive collision bias)
    for w in words:
        h = _stable_hash("w", w)
        bucket = 16 + (h % proj_span)
        sign = 1.0 if (h >> 16) & 1 == 0 else -1.0
        vec[bucket] += 1.2 * sign

    # Word bigrams (captures multi-word concepts like "operating reserve", "chapter 3", "computer science")
    for i in range(len(words) - 1):
        bg = f"{words[i]}_{words[i + 1]}"
        h = _stable_hash("b", bg)
        bucket = 16 + (h % proj_span)
        sign = 1.0 if (h >> 16) & 1 == 0 else -1.0
        vec[bucket] += 1.0 * sign

    # Character 3-grams (morphology & Hinglish spelling tolerance)
    for ng in _char_ngrams(norm, 3):
        h = _stable_hash("c", ng)
        bucket = 16 + (h % proj_span)
        sign = 1.0 if (h >> 16) & 1 == 0 else -1.0
        vec[bucket] += 0.3 * sign

    norm_val = float(np.linalg.norm(vec))
    if norm_val > 0:
        vec /= norm_val
    return vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    score = float(np.dot(a, b) / (na * nb))
    return max(0.0, min(1.0, score))


def best_semantic_match(
    query: str,
    examples: Iterable[str],
    *,
    extra_keywords: Optional[Iterable[str]] = None,
) -> Tuple[float, Optional[str]]:
    """
    Compare query intent against administrator-defined restricted examples and synonyms.
    Returns (similarity_score, matched_example).
    Note: Score is a similarity heuristic, not a calibrated probability.
    """
    q_norm = normalize_text(query)
    q_vec = embed_text(q_norm)
    q_words = set(re.findall(r"[\w\u0900-\u097F]+", q_norm))

    best_score = 0.0
    best_example: Optional[str] = None

    for ex in examples:
        if not ex or not ex.strip():
            continue
        ex_vec = embed_text(ex)
        sim = cosine_similarity(q_vec, ex_vec)

        ex_norm = normalize_text(ex)
        ex_words = set(re.findall(r"[\w\u0900-\u097F]+", ex_norm))
        for kws in CONCEPT_CLUSTERS.values():
            q_hit = any((k in q_words) or (" " in k and k in q_norm) for k in kws)
            ex_hit = any((k in ex_words) or (" " in k and k in ex_norm) for k in kws)
            if q_hit and ex_hit:
                sim = min(1.0, sim + 0.25)
                break

        if sim > best_score:
            best_score = sim
            best_example = ex

    if extra_keywords:
        for kw in extra_keywords:
            kw_norm = normalize_text(kw)
            if not kw_norm:
                continue
            if kw_norm in q_words or (" " in kw_norm and kw_norm in q_norm):
                best_score = max(best_score, 0.88)
                best_example = best_example or kw

    return round(best_score, 3), best_example
