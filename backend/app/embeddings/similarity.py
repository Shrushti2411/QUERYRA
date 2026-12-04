"""NumPy-based vector norm and cosine similarity utilities."""

from collections.abc import Sequence

import numpy as np


def _to_1d_float_array(vector: Sequence[float] | np.ndarray, name: str = "vector") -> np.ndarray:
    """Convert an input sequence to a finite 1D float64 NumPy array."""
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D vector, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf).")
    return arr


def l2_norm(vector: Sequence[float] | np.ndarray) -> float:
    """Return the Euclidean (L2) norm ||v||_2 of a 1D vector."""
    arr = _to_1d_float_array(vector)
    return float(np.linalg.norm(arr))


def cosine_similarity(
    vec_a: Sequence[float] | np.ndarray,
    vec_b: Sequence[float] | np.ndarray,
) -> float:
    """Compute cosine similarity between two equal-length vectors using NumPy.

    Formula: cos(theta) = (a · b) / (||a||_2 * ||b||_2)
    For L2-normalized vectors (||a||_2 = ||b||_2 = 1), this equals the dot product.
    """
    a = _to_1d_float_array(vec_a, name="vec_a")
    b = _to_1d_float_array(vec_b, name="vec_b")

    if a.shape != b.shape:
        raise ValueError(
            f"Vector dimension mismatch: {a.shape[0]} vs {b.shape[0]}."
        )

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Cosine similarity is undefined for zero-magnitude vectors.")

    score = float(np.dot(a, b) / (norm_a * norm_b))
    # Clamp floating-point rounding drift (e.g. 1.0000000000000002 -> 1.0)
    return float(np.clip(score, -1.0, 1.0))


def cosine_similarity_matrix(
    query_vector: Sequence[float] | np.ndarray,
    passage_vectors: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Compute cosine similarity between one query vector (D,) and N passages (N, D)."""
    q = _to_1d_float_array(query_vector, name="query_vector")
    matrix = np.asarray(passage_vectors, dtype=np.float64)

    if matrix.ndim != 2:
        raise ValueError(
            f"passage_vectors must be a 2D matrix of shape (N, D), got {matrix.shape}."
        )
    if matrix.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if matrix.shape[1] != q.shape[0]:
        raise ValueError(
            f"Dimension mismatch: query has {q.shape[0]} dims, passages have {matrix.shape[1]}."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("passage_vectors contains non-finite values (NaN or Inf).")

    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:
        raise ValueError("query_vector must have non-zero magnitude.")

    row_norms = np.linalg.norm(matrix, axis=1)
    if np.any(row_norms == 0.0):
        raise ValueError("passage_vectors contains a zero-magnitude vector.")

    scores = (matrix @ q) / (row_norms * q_norm)
    return np.clip(scores, -1.0, 1.0)
