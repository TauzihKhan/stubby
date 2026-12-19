"""Upload command orchestration."""

from pathlib import Path

from langchain_core.documents import Document

from src.commands.upload.chunker import chunk_documents
from src.commands.upload.copy import copy_pdfs
from src.commands.upload.loader import load_pdf_text


def upload(module: str, source_dir: Path) -> bool:
    """Copy PDFs, load their text, and split the resulting page documents."""
    is_copy_success = copy_pdfs(module=module, source_dir=source_dir)
    pdf_texts: list[Document] = load_pdf_text(source_dir=source_dir)
    chunks = chunk_documents(pdf_texts)

    print(f"Created {len(chunks)} chunk(s).")
    print(f"{chunks[1] = }")

    return is_copy_success
