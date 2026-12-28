"""Upload command orchestration."""

from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from numpy.typing import NDArray

from src.commands.upload.chunker import chunk_documents
from src.commands.upload.copy import DATA_DIR, copy_pdfs
from src.commands.upload.embedder import encode_documents
from src.commands.upload.index_vector_store import save_vector_store
from src.commands.upload.loader import load_pdf_text
from src.utils.encoder_model import DEFAULT_MODEL_NAME
from src.utils.validation import validate_module


def upload(module: str, source_dir: Path) -> bool:
    """Copy PDFs and persist the module's complete text vector store."""

    validate_module(module)
    is_copy_success = copy_pdfs(module=module, source_dir=source_dir)

    if not is_copy_success:
        return False

    module_dir = DATA_DIR / module

    pdf_texts: list[Document] = load_pdf_text(source_dir=module_dir / "raw")
    chunks: list[Document] = chunk_documents(pdf_texts)

    print(f"Created {len(chunks)} chunk(s).")

    encodings: NDArray[np.float32] = encode_documents(
        chunks, model_name=DEFAULT_MODEL_NAME
    )

    print(
        f"Generated {encodings.shape[0]} encoding(s) "
        f"of {encodings.shape[1]} dimensions.",
    )

    save_vector_store(
        module_dir / "store",
        chunks,
        encodings,
        model_name=DEFAULT_MODEL_NAME,
    )

    return True
