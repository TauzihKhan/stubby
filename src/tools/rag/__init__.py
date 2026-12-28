"""Single-question retrieval and generation workflow for Stubby."""

import re
from collections.abc import Sequence
from pathlib import Path

from langchain.tools import tool
from langchain_core.documents import Document

from src.commands.ask.dataclasses import AskResponse, SourceReference
from src.commands.upload.copy import DATA_DIR
from src.commands.upload.index_vector_store import load_vector_store
from src.tools.rag.generate_answer import generate_answer
from src.tools.rag.input_encoder import encode_question
from src.tools.rag.match_k_best import match_k_best
from src.tools.rag.plan_query import plan_query
from src.utils.encoder_model import DEFAULT_MODEL_NAME

RAG_MODEL_NAME = "mistral"

# Quoted forms allow spaces. Single quotes must not touch a word, so that
# apostrophes (as in "What's") are not read as opening quotes.
_PDF_REFERENCE = re.compile(
    r"""`([^`\n]+\.pdf)`|"([^"\n]+\.pdf)"|(?<!\w)'([^'\n]+\.pdf)'(?!\w)|"""
    r"(?<![\w.+-])([\w.+-]+\.pdf)(?!\w|\.\w)",
    flags=re.IGNORECASE,
)


@tool(parse_docstring=True, response_format="content_and_artifact")
def answer_module_question(
    question: str,
    module: str,
    *,
    k: int = 5,
) -> tuple[str, AskResponse]:
    """Answer a question on a specified module using its uploaded materials.

    Use this tool whenever the student asks a study question about a module,
    including definitions, explanations, comparisons, examples and case facts.
    Call it even for familiar topics: it answers according to the specified
    module's materials rather than general knowledge. For example, use it for
    "How does my lecturer define overfitting?" with the selected module.

    It searches the specified module's existing store and returns an answer with
    filename/page references, or a clarification question. It has no web access.

    Supply a self-contained question with any relevant context. To restrict the
    search to particular PDFs, include their filenames in the question; quote
    filenames containing spaces. Filename matching is case-insensitive.

    The result contains either an answer and retrieved filename/page references,
    or a clarification question to relay to the student. References identify
    retrieved evidence, not independently verified claims. Each call is stateless;
    include the original request and any clarification in a subsequent call.

    Materials must already be uploaded and indexed. This tool does not upload
    files or rebuild the store. Encoder and Ollama errors propagate to the caller.

    Args:
        question: Original question passed unchanged to answer generation.
        module: Exact module identifier supplied by the application, such as
            EVAL_A or CS2040. Use it directly; do not infer a title from the topic.
        k: Positive maximum matches per focused query's encoder chunk.

    Returns:
        Plain text for the model plus the typed response as an internal artifact.
        The text contains the answer and sources, or a clarification question.

    Raises:
        ValueError: If input, module materials, store or query plan
            is invalid, or a named PDF has no indexed chunks in this module.
        OSError: If module directories or store files cannot be read.
    """
    response = _module_qa_tool(question, module, model=RAG_MODEL_NAME, k=k)
    if response.clarification is not None:
        return f"Clarification required: {response.clarification}", response

    if not response.sources:
        return response.answer, response

    sources = "\n".join(
        f"- {source.filename}, p. {source.page}" for source in response.sources
    )
    return f"{response.answer}\n\nSources:\n{sources}", response


def _module_qa_tool(
    question: str,
    module: str,
    model: str,
    *,
    k: int = 5,
) -> AskResponse:
    """Run the RAG workflow and return a typed answer or clarification response."""
    if not question.strip():
        raise ValueError("Question must contain nonblank text.")
    if not module.strip() or module in {".", ".."} or "/" in module or "\\" in module:
        raise ValueError("Module must be a single directory name.")
    if not model.strip():
        raise ValueError("Chat model name must not be blank.")
    if k <= 0:
        raise ValueError("Number of matches k must be greater than zero.")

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
