"""Generate local embeddings for document chunks."""

import numpy as np
from langchain_core.documents import Document
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer


def encode_documents(
    documents: list[Document],
    *,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 32,
) -> NDArray[np.float32]:
    """Encode chunk text into normalized vectors using a local model.

    Each vector is of length 1, with the same origin point, in a 383-dimensional sphere space.
    The default model is a small, fast, and accurate English model.

    The model is downloaded on first use and cached by Sentence Transformers.
    Document content and metadata remain unchanged.

    Args:
        documents: Nonempty document chunks in their original order.
        model_name: Sentence Transformers model name or local model directory.
        batch_size: Number of chunks encoded per batch.

    Returns:
        A float32 array with shape (number of chunks, embedding dimensions).
        Row i corresponds to documents[i]. The default model has 384 dimensions.

    Raises:
        ValueError: If documents are empty, contain blank text, or batch size
            is not positive.
        OSError: If the embedding model cannot be downloaded or loaded.
    """
    if not documents:
        raise ValueError("No document chunks to embed.")
    if batch_size <= 0:
        raise ValueError("Embedding batch size must be greater than zero.")

    texts = [document.page_content for document in documents]

    if any(not text.strip() for text in texts):
        raise ValueError("Document chunks must contain nonblank text.")

    model = SentenceTransformer(model_name)
    encodings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.ascontiguousarray(encodings, dtype=np.float32)
