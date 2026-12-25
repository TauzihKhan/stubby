"""Rank knowledge-base encodings against question encodings."""

import heapq

import numpy as np
from numpy.typing import NDArray


def match_k_best(
    input_encodings: NDArray[np.float32],
    knowledge_encodings: NDArray[np.float32],
    k: int = 5,
) -> list[list[tuple[int, float]]]:
    """Find the best k knowledge-base matches for each question chunk.

    Both arrays must contain unit-length encodings from the same encoder, so
    their matrix product gives cosine similarity. Build a heap of negative
    scores and row indices, then pop the best matches without sorting all rows.
    Row indices also resolve score ties without comparing NumPy arrays.

    Args:
        input_encodings: Normalized question encodings with shape (queries, dims).
        knowledge_encodings: Normalized module encodings with shape (rows, dims),
            in the same order as the stored document chunks.
        k: Maximum matches per question chunk. Zero returns empty match lists.

    Returns:
        One list per question chunk, containing (knowledge row index, score)
        pairs in descending score order. Ties prefer the lower row index.
        If k exceeds the knowledge-base size, return all available matches.

    Raises:
        ValueError: If k is negative, array shapes are incompatible, or encodings
            contain nonfinite values.

    Complexity:
        For q question chunks, n knowledge rows and d dimensions, matrix scoring
        costs O(q * n * d). Heap selection costs O(n + k * log n) per question
        chunk, with k capped at n. No full sort is performed.
    """
    if k < 0:
        raise ValueError("Number of matches k must be nonnegative.")
    if input_encodings.ndim != 2 or knowledge_encodings.ndim != 2:
        raise ValueError("Question and knowledge encodings must be 2D arrays.")
    if (
        input_encodings.shape[1] == 0
        or input_encodings.shape[1] != knowledge_encodings.shape[1]
    ):
        raise ValueError("Question and knowledge encoding dimensions must match.")
    if (
        not np.isfinite(input_encodings).all()
        or not np.isfinite(
            knowledge_encodings,
        ).all()
    ):
        raise ValueError("Encodings must contain finite values.")

    num_of_matches = min(k, knowledge_encodings.shape[0])
    if num_of_matches == 0:
        return [[] for _ in range(input_encodings.shape[0])]

    similarities = input_encodings @ knowledge_encodings.T
    matches: list[list[tuple[int, float]]] = []
    for scores in similarities:
        # "row" is used to index the Documents
        heap = [(-float(score), row) for row, score in enumerate(scores)]
        heapq.heapify(heap)

        query_matches: list[tuple[int, float]] = []
        for _ in range(num_of_matches):
            negative_score, row = heapq.heappop(heap)
            query_matches.append((row, -negative_score))
        matches.append(query_matches)

    return matches
