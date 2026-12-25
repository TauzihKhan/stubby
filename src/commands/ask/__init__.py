"""Single-question retrieval and generation workflow for Stubby."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.documents import Document

from src.commands.ask.generate_answer import generate_answer
from src.commands.ask.input_encoder import encode_question
from src.commands.ask.match_k_best import match_k_best
from src.commands.upload.copy import DATA_DIR
from src.commands.upload.index_vector_store import load_vector_store
from src.utils.encoder_model import DEFAULT_MODEL_NAME


@dataclass(slots=True)
class SourceReference:
    """Filename and one-based page of a retrieved source."""

    filename: str
    page: int


@dataclass(slots=True)
class AskResponse:
    """Generated answer and unique retrieved source references."""

    answer: str
    sources: list[SourceReference]


def _filename_rows(question: str, documents: Sequence[Document]) -> list[int] | None:
    """Resolve explicit PDF names to original store rows before similarity scoring.

    Match names case-insensitively. Quotes or backticks allow spaces in names.
    Return None when no PDF is named, preserving module-wide retrieval.

    Raises:
        ValueError: If any named PDF has no indexed chunks in the module.
    """
    references = re.finditer(
        r"""`([^`\n]+\.pdf)`|"([^"\n]+\.pdf)"|'([^'\n]+\.pdf)'|"""
        r"(?<![\w.+-])([\w.+-]+\.pdf)(?!\w|\.\w)",
        question,
        flags=re.IGNORECASE,
    )
    requested = {
        next(name for name in reference.groups() if name is not None).casefold()
        for reference in references
    }
    if not requested:
        return None

    available = {document.metadata["source"].casefold() for document in documents}
    missing = requested - available
    if missing:
        raise ValueError(
            "Requested PDF(s) not found in this module's indexed materials: "
            f"{', '.join(sorted(missing))}. Upload the requested PDFs first.",
        )

    return [
        row
        for row, document in enumerate(documents)
        if document.metadata["source"].casefold() in requested
    ]


def _provide_sources(matches, documents):
    sources: list[SourceReference] = []
    seen_sources: set[tuple[str, int]] = set()

    for query_matches in matches:
        for row, _score in query_matches:
            metadata = documents[row].metadata
            reference = (metadata["source"], metadata["page"])
            if reference not in seen_sources:
                sources.append(SourceReference(*reference))
                seen_sources.add(reference)

    return sources


def ask(
    question: str,
    module: str,
    model: str,
    modes: Sequence[str] | None = None,
    *,
    k: int = 5,
) -> AskResponse:
    """Retrieve module evidence and generate one independent answer.

    Require uploaded raw PDFs and an existing store before loading any models.
    Retrieval uses matrix scoring and heap selection from match_k_best().
    Explicit PDF filenames restrict candidate chunks before scoring. Names are
    case-insensitive; quote or backtick filenames containing spaces.

    Args:
        question: Original question passed unchanged to answer generation.
        module: Explicit module directory name under data/.
        model: Local Ollama chat model name, independent of the text encoder.
        modes: Optional mode selection. Only the basic Teacher workflow is
            available; mode-specific agent guidance and tools are not yet added.
        k: Positive maximum matches per question chunk.

    Returns:
        Answer text and distinct filename/page references from retrieved evidence.
        References identify supplied evidence, not independently verified claims.

    Raises:
        ValueError: If input, mode selection, module materials or store is invalid,
            or a named PDF has no indexed chunks in this module.
        OSError: If module directories or store files cannot be read.

    Encoder and Ollama errors propagate to the caller.
    """
    if not question.strip():
        raise ValueError("Question must contain nonblank text.")
    if not module.strip() or module in {".", ".."} or "/" in module or "\\" in module:
        raise ValueError("Module must be a single directory name.")
    if not model.strip():
        raise ValueError("Chat model name must not be blank.")
    if k <= 0:
        raise ValueError("Number of matches k must be greater than zero.")
    if modes is not None and any(mode != "teacher" for mode in modes):
        raise ValueError("Only the basic Teacher workflow is currently available.")

    module_dir = DATA_DIR / module
    raw_dir = module_dir / "raw"
    has_pdfs = raw_dir.is_dir() and any(
        path.is_file() and path.suffix.lower() == ".pdf" for path in raw_dir.iterdir()
    )

    if not has_pdfs:
        raise ValueError(
            f"Module {module} has no raw PDFs. Upload materials first.",
        )

    store_dir = module_dir / "store"
    required_files = {"index.faiss", "documents.json"}
    has_vector_store = all((store_dir / name).is_file() for name in required_files)

    if not has_vector_store:
        raise ValueError(
            f"Module {module} has no complete vector store. Upload materials first.",
        )

    index, documents = load_vector_store(store_dir, model_name=DEFAULT_MODEL_NAME)
    candidate_rows = _filename_rows(question, documents)
    input_encodings = encode_question(question, model_name=DEFAULT_MODEL_NAME)
    knowledge_encodings = index.reconstruct_n(0, index.ntotal)
    if candidate_rows is not None:
        knowledge_encodings = knowledge_encodings[candidate_rows]
    matches = match_k_best(input_encodings, knowledge_encodings, k=k)
    if candidate_rows is not None:
        matches = [
            [(candidate_rows[row], score) for row, score in query_matches]
            for query_matches in matches
        ]
    answer = generate_answer(
        question,
        documents,
        matches,
        model=model,
    )

    sources = _provide_sources(matches, documents)

    return AskResponse(answer=answer, sources=sources)
