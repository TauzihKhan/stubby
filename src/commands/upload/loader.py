"""Load text-based PDFs as LangChain documents."""

from pathlib import Path

import pymupdf
from langchain_core.documents import Document


def extract_pdf(source, pages):
    with pymupdf.open(source) as pdf:
        if pdf.needs_pass:
            raise ValueError(f"PDF is password-protected: {source.name}")
        for page_number, page in enumerate(pdf, start=1):  # pyright: ignore
            text = page.get_text().strip()
            if not text:
                continue

            pages.append(
                Document(
                    page_content=text,
                    metadata={"source": source.name, "page": page_number},
                )
            )


def load_pdf_text(source_dir: Path) -> list[Document]:
    """Read immediate PDFs into documents with filename and one-based page metadata.

    Return one document per nonblank page. No OCR is performed. A PDF without
    extractable text produces an error rather than silently loading no content.

    Raises:
        ValueError: If the directory is invalid, contains no PDFs, or a PDF
            is unreadable, password-protected, or has no extractable text.
        OSError: If the directory or a PDF cannot be read.
    """
    source_dir = Path(source_dir)
    if not source_dir.is_dir():
        raise ValueError(f"PDF directory does not exist: {source_dir}")

    documents: list[Document] = []
    for source in source_dir.iterdir():
        if not source.is_file() or source.suffix.lower() != ".pdf":
            continue

        pages: list[Document] = []
        try:
            extract_pdf(source, pages)
        except (pymupdf.FileDataError, RuntimeError) as error:
            raise ValueError(f"Cannot load PDF {source.name}: {error}") from error

        if not pages:
            raise ValueError(f"PDF has no extractable text: {source.name}")

        documents.extend(pages)

    if not documents:
        raise ValueError(f"No PDFs found in: {source_dir}")

    print(f"Loaded {len(documents)} PDF page(s).")
    return documents
