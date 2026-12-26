"""Single-question retrieval and generation workflow for Stubby."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from src.tools.rag.generate_answer import generate_answer
from src.tools.rag.input_encoder import encode_question
from src.tools.rag.match_k_best import match_k_best
from src.tools.rag.plan_query import plan_query
from src.commands.upload.copy import DATA_DIR
from src.commands.upload.index_vector_store import load_vector_store
from src.utils.encoder_model import DEFAULT_MODEL_NAME

# Quoted forms allow spaces. Single quotes must not touch a word, so that
# apostrophes (as in "What's") are not read as opening quotes.
_PDF_REFERENCE = re.compile(
    r"""`([^`\n]+\.pdf)`|"([^"\n]+\.pdf)"|(?<!\w)'([^'\n]+\.pdf)'(?!\w)|"""
    r"(?<![\w.+-])([\w.+-]+\.pdf)(?!\w|\.\w)",
    flags=re.IGNORECASE,
)


@dataclass(slots=True)
class SourceReference:
    """Identify a retrieved source page.

    Attributes:
        filename: Original PDF filename from the stored document metadata.
        page: One-based page number within the PDF.
    """

    filename: str
    page: int


@dataclass(slots=True)
class AskResponse:
    """Represent either a generated answer or a request for missing context.

    Attributes:
        answer: Generated answer text, empty when clarification is required.
        sources: Unique retrieved source pages, empty for clarification responses.
            These identify supplied evidence rather than verified citations.
        clarification: Follow-up question from the planner, or None for an answer.
    """

    answer: str
    sources: list[SourceReference]
    clarification: str | None = None


def rag_search_tool(
    question: str,
    module: str,
    model: str,
    modes: Sequence[str] | None = None,
    *,
    k: int = 5,
) -> AskResponse:
    """Plan a question, then clarify or retrieve evidence and generate an answer.

    Require uploaded raw PDFs and an existing store before loading any models.
    Retrieval uses matrix scoring and heap selection from match_k_best().
    Explicit PDF filenames restrict candidate chunks before scoring. Names are
    case-insensitive; quote or backtick filenames containing spaces.
    Encoder and Ollama errors propagate to the caller.

    Args:
        question: Original question passed unchanged to answer generation.
        module: Explicit module directory name under data/.
        model: Local Ollama model used for planning and answer generation,
            independent of the text encoder.
        modes: Optional mode selection. Only the basic Teacher workflow is
            available; mode-specific agent guidance and tools are not yet added.
        k: Positive maximum matches per focused query's encoder chunk.

    Returns:
        Answer text and retrieved references, or a clarification question with an
        empty answer and no sources. Each call is stateless; resubmit the original
        question with the missing context when clarification is requested.

    Raises:
        ValueError: If input, mode selection, module materials, store or query plan
            is invalid, or a named PDF has no indexed chunks in this module.
        OSError: If module directories or store files cannot be read.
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

    store_dir = _find_store_dir(module)
    index, documents = load_vector_store(store_dir, model_name=DEFAULT_MODEL_NAME)

    question_rows = _filename_rows(question, documents)
    filenames = _filenames_in_rows(documents, question_rows)
    plan = plan_query(question, filenames, model=model)
    if plan.status == "needs_clarification":
        return AskResponse(answer="", sources=[], clarification=plan.clarification)

    matches = _retrieve_matches(
        plan.queries, index, documents, default_rows=question_rows, k=k
    )
    answer = generate_answer(
        question,
        documents,
        matches,
        model=model,
        queries=[query.question for query in plan.queries],
    )
    return AskResponse(answer=answer, sources=_provide_sources(matches, documents))


def _find_store_dir(module: str) -> Path:
    """Locate a module store after checking uploaded PDFs and required artifacts.

    Args:
        module: Validated module directory name under DATA_DIR.

    Returns:
        Path to the directory containing index.faiss and documents.json.

    Raises:
        ValueError: If raw PDFs or either store artifact are missing.
        OSError: If the module's raw directory cannot be inspected.
    """
    module_dir = DATA_DIR / module
    raw_dir = module_dir / "raw"
    has_pdfs = raw_dir.is_dir() and any(
        path.is_file() and path.suffix.lower() == ".pdf" for path in raw_dir.iterdir()
    )
    if not has_pdfs:
        raise ValueError(f"Module {module} has no raw PDFs. Upload materials first.")

    store_dir = module_dir / "store"
    required_files = ("index.faiss", "documents.json")
    if not all((store_dir / name).is_file() for name in required_files):
        raise ValueError(
            f"Module {module} has no complete vector store. Upload materials first."
        )
    return store_dir


def _filename_rows(
    question: str,
    documents: Sequence[Document],
    filenames: Sequence[str] | None = None,
) -> list[int] | None:
    """Resolve explicit PDF names to original store rows before similarity scoring.

    Use filenames if given, otherwise the names found in the question. Return
    None when no PDF is named, preserving module-wide retrieval.

    Args:
        question: Text to inspect when filenames is None.
        documents: Stored chunks in their original vector-store row order.
        filenames: Optional explicit names overriding extraction from question.
            An empty sequence selects no filename filter.

    Returns:
        Matching original row indices in store order, or None for all rows.
        Filename comparison is case-insensitive.

    Raises:
        ValueError: If any named PDF has no indexed chunks in the module.
    """
    names = _extract_filenames(question) if filenames is None else filenames
    requested = {name.casefold() for name in names}
    if not requested:
        return None

    _check_files_indexed(requested, documents)
    return [
        row
        for row, document in enumerate(documents)
        if document.metadata["source"].casefold() in requested
    ]


def _extract_filenames(question: str) -> list[str]:
    """Extract PDF names, preserving spelling, occurrence order and duplicates.

    Recognize bare filenames and names enclosed in quotes or backticks. Quoted
    names may contain spaces; ordinary word apostrophes do not open a quote.
    """
    return [
        next(name for name in match.groups() if name is not None)
        for match in _PDF_REFERENCE.finditer(question)
    ]


def _check_files_indexed(requested: set[str], documents: Sequence[Document]) -> None:
    """Check that every requested filename has indexed chunks.

    Args:
        requested: Filenames already normalized with str.casefold().
        documents: Stored chunks with source filenames in their metadata.

    Raises:
        ValueError: If any requested filename is absent from the indexed sources.
    """
    available = {document.metadata["source"].casefold() for document in documents}
    missing = requested - available
    if missing:
        raise ValueError(
            "Requested PDF(s) not found in this module's indexed materials: "
            f"{', '.join(sorted(missing))}. Upload the requested PDFs first."
        )


def _filenames_in_rows(
    documents: Sequence[Document], rows: list[int] | None
) -> list[str]:
    """Collect source filenames available to the query planner.

    Args:
        documents: Stored chunks in their original vector-store row order.
        rows: Selected original row indices, or None to include all documents.

    Returns:
        Distinct source filenames in first-occurrence order, retaining their case.
    """
    selected = documents if rows is None else [documents[row] for row in rows]
    return list(dict.fromkeys(document.metadata["source"] for document in selected))


def _retrieve_matches(
    queries, index, documents: Sequence[Document], *, default_rows, k: int
) -> list[list[tuple[int, float]]]:
    """Retrieve a separate evidence group for each focused query.

    Reconstruct knowledge encodings once and preserve the query order. Explicit
    query filenames override the default row selection.

    Args:
        queries: Planned queries exposing question text and optional filenames.
        index: Loaded FAISS index whose rows align with documents.
        documents: Stored chunks in the index's original row order.
        default_rows: Original-question filename scope, or None for all rows.
        k: Maximum matches per encoder chunk of each focused query.

    Returns:
        One list of (original store row, cosine score) pairs per focused query.
        Each list combines the matches from that query's encoder chunks.

    Raises:
        ValueError: If a query names an unindexed PDF, query encoding fails
            validation, or the encoding matrices are incompatible.
    """
    encodings = index.reconstruct_n(0, index.ntotal)
    matches = []
    for query in queries:
        rows = (
            _filename_rows("", documents, filenames=query.filenames)
            if query.filenames
            else default_rows
        )
        matches.append(_match_query(query.question, encodings, rows, k))
    return matches


def _match_query(
    question: str, encodings, rows: list[int] | None, k: int
) -> list[tuple[int, float]]:
    """Encode a focused question and match it against selected knowledge rows.

    Args:
        question: Self-contained focused question to encode.
        encodings: Normalized knowledge matrix in original vector-store row order.
        rows: Candidate row indices, or None to score the complete matrix.
        k: Maximum matches per encoder chunk, capped at the candidate count.

    Returns:
        (Original store row, cosine score) pairs in encoder-chunk order. Matches
        within each chunk are ranked by score; repeated rows are retained.

    Raises:
        ValueError: If question encoding or similarity matching rejects the input.
    """
    candidates = encodings if rows is None else encodings[rows]
    query_encodings = encode_question(question, model_name=DEFAULT_MODEL_NAME)
    chunk_results = match_k_best(query_encodings, candidates, k=k)
    return [
        (row if rows is None else rows[row], score)
        for chunk_matches in chunk_results
        for row, score in chunk_matches
    ]


def _provide_sources(matches, documents) -> list[SourceReference]:
    """Collect unique source pages from the matched document rows.

    Args:
        matches: Per-query lists of (original store row, score) pairs.
        documents: Stored chunks with source filenames and one-based page metadata.

    Returns:
        Source references deduplicated by filename and page in first-match order.
    """
    references = dict.fromkeys(
        (documents[row].metadata["source"], documents[row].metadata["page"])
        for query_matches in matches
        for row, _score in query_matches
    )
    return [SourceReference(*reference) for reference in references]
