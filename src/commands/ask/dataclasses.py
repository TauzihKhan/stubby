"""Response types for the ask API and agent entry point."""

from dataclasses import dataclass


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
