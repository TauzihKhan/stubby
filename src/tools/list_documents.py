"""List uploaded PDF materials and their page counts for a module."""

from pathlib import Path
from typing import Annotated

import pymupdf
from langchain.tools import tool
from langchain_core.tools import InjectedToolArg

from src.utils.validation import validate_module

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@tool
def list_documents(module: Annotated[str, InjectedToolArg]) -> str:
    """List uploaded documents and their page counts. Use for questions about available files or document length."""
    validate_module(module)

    raw_dir = DATA_DIR / module / "raw"
    if not raw_dir.is_dir():
        return f"No PDF materials uploaded for module {module}."

    documents = []
    for path in sorted(raw_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".pdf":
            continue
        try:
            with pymupdf.open(path) as pdf:
                if pdf.needs_pass:
                    raise ValueError(f"PDF is password-protected: {path.name}")
                documents.append(f"- {path.name}: {pdf.page_count} page(s)")

        except (pymupdf.FileDataError, RuntimeError) as error:
            raise ValueError(f"Cannot read PDF {path.name}: {error}") from error

    if not documents:
        return f"No PDF materials uploaded for module {module}."

    return "\n".join(documents)
