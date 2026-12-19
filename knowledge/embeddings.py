from typing import List
import numpy as np
from core.semantic_matcher import embed_text


def compute_embedding(text: str) -> List[float]:
    vec: np.ndarray = embed_text(text)
    return vec.tolist()
