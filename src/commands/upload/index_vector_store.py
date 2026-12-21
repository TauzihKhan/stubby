"""Persist module vectors and their matching document chunks."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np
from langchain_core.documents import Document
from numpy.typing import NDArray


def replace_artifacts(store_dir: Path, index: faiss.Index, index_payload: str) -> None:
    """Stage the index and document JSON before replacing existing store files.

    Both files are fully written before replacement begins. Each replacement is
    atomic, but the pair is not: interruption between replacements can leave an
    index and document JSON from different snapshots. Temporary files are cleaned
    up when the context exits, including when a write or replacement fails.

    Args:
        store_dir: Existing directory containing the module's vector store.
        index: FAISS index to write to index.faiss.
        index_payload: JSON string containing chunk text, metadata and encoder
            settings, written to documents.json as UTF-8.

    Raises:
        OSError: If staging, writing or replacing either file fails. FAISS write
            errors are converted from RuntimeError with the original cause.
    """
    with TemporaryDirectory(dir=store_dir) as temporary:
        staging = Path(temporary)

        try:
            faiss.write_index(index, str(staging / "index.faiss"))
            (staging / "documents.json").write_text(index_payload, encoding="utf-8")
        except RuntimeError as error:
            raise OSError(
                f"Cannot write FAISS index in {store_dir}: {error}",
            ) from error

        (staging / "index.faiss").replace(store_dir / "index.faiss")
        (staging / "documents.json").replace(store_dir / "documents.json")


def save_vector_store(
    store_dir: Path,
    documents: list[Document],
    encodings: NDArray[np.float32],
    *,
    model_name: str,
) -> Path:
    """Replace a store with a complete snapshot of chunks and normalized vectors.

    Vector row i matches document i in documents.json. The stored encoder name
    lets loading reject a different query encoder. Replacing the snapshot avoids
    appending duplicate chunks when the same module is indexed again. The payload
    dictionary is serialized into index_payload, then replace_artifacts() stages
    and replaces the index and document JSON files.

    Args:
        store_dir: Module's store directory.
        documents: Chunks in the same order as the encoding rows.
        encodings: Normalized, C-contiguous float32 matrix from encode_documents(),
            with one vector per chunk.
        model_name: Encoder used to produce the encodings.

    Returns:
        Directory containing index.faiss and documents.json.

    Raises:
        ValueError: If vectors are invalid, counts differ, or metadata cannot
            be serialized as JSON.
        OSError: If the store cannot be written.
    """
    if encodings.ndim != 2 or not documents or encodings.shape[1] == 0:
        raise ValueError("Provide document chunks and a nonempty encoding matrix.")
    if encodings.shape[0] != len(documents):
        raise ValueError("Encoding count must match document chunk count.")

    norms = np.linalg.norm(encodings, axis=1)

    if not np.isfinite(encodings).all() or not np.isfinite(norms).all():
        raise ValueError("Encodings must contain finite values.")
    if np.any(norms == 0):
        raise ValueError("Encodings must not contain zero-length vectors.")

    index = faiss.IndexFlatIP(encodings.shape[1])
    # faiss copies the data, so encodings can be freed after this call.
    index.add(encodings)

    payload = {
        "model_name": model_name,
        "dimensions": index.d,
        "normalized": True,
        "documents": [
            {"page_content": document.page_content, "metadata": document.metadata}
            for document in documents
        ],
    }

    try:
        index_payload = json.dumps(
            payload, ensure_ascii=False, indent=2, allow_nan=False
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Document metadata must be JSON serializable.") from error

    store_dir = Path(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    artifacts = [index, index_payload]

    replace_artifacts(store_dir, index=artifacts[0], index_payload=artifacts[1])

    print(f"Saved {index.ntotal} vector(s) to {store_dir}.")
    return store_dir


def load_vector_store(
    store_dir: Path,
    *,
    model_name: str,
) -> tuple[faiss.Index, list[Document]]:
    """Load vectors and ordered chunks without running the encoder.

    Raises:
        ValueError: If the files are invalid, the encoder differs, or vector
            dimensions and document counts do not match the saved metadata.
        OSError: If store files cannot be read.
    """
    store_dir = Path(store_dir)
    payload = json.loads((store_dir / "documents.json").read_text(encoding="utf-8"))

    try:
        saved_model_name = payload["model_name"]
        dimensions = payload["dimensions"]
        is_normalized = payload["normalized"]
        documents = [Document(**document) for document in payload["documents"]]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid document metadata in {store_dir}.") from error

    if saved_model_name != model_name:
        raise ValueError("Encoder model does not match the stored vectors.")

    try:
        index = faiss.read_index(str(store_dir / "index.faiss"))
    except RuntimeError as error:
        raise ValueError(
            f"Cannot load FAISS index from {store_dir}: {error}",
        ) from error

    if (
        not documents
        or index.ntotal != len(documents)
        or index.d != dimensions
        or index.metric_type != faiss.METRIC_INNER_PRODUCT
        or is_normalized is not True
    ):
        raise ValueError("FAISS index does not match the document metadata.")

    return index, documents
