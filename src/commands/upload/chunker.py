"""Split extracted page content into overlapping LangChain documents."""

from langchain_core.documents import Document

from src.utils.splitter_model import get_splitter


def chunk_documents(
    documents: list[Document],
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Document]:
    """Split document text while preserving each document's source metadata.

    Prefer paragraph, line and word boundaries before splitting characters.
    Documents are split independently, keeping their page references separate.
    The input may contain native text or combined text and visual descriptions.
    Repeated calls with the same settings reuse the shared character splitter.

    Args:
        documents: Extracted page documents. An empty sequence returns no chunks.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Target overlap in characters between adjacent chunks.

    Returns:
        New documents containing chunk text and a copy of the original metadata.

    Raises:
        ValueError: If chunk size is not positive or overlap is outside the range
            from zero up to, but excluding, chunk size.
    """

    splitter = get_splitter(chunk_size, chunk_overlap)
    return splitter.split_documents(documents)
