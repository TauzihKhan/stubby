"""Shared document splitter, initialized on first use."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from langchain_text_splitters import RecursiveCharacterTextSplitter

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


@lru_cache(maxsize=1)
def _create_splitter(
    chunk_size: int,
    chunk_overlap: int,
    tokenizer: PreTrainedTokenizerBase | None,
) -> RecursiveCharacterTextSplitter:
    if tokenizer is not None:
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=lambda text: len(tokenizer.tokenize(text)),
        )
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def get_splitter(
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    *,
    tokenizer: PreTrainedTokenizerBase | None = None,
) -> RecursiveCharacterTextSplitter:
    """Reuse the splitter for the most recently requested settings in this process.

    Measure chunk size and overlap in characters by default, or tokens when a
    tokenizer is provided. Token counts exclude special tokens; callers must
    reserve space for them. Changing settings replaces the cached instance.

    Raises:
        ValueError: If chunk size is not positive or overlap is outside the range
            from zero up to, but excluding, chunk size.
    """
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be nonnegative and less than chunk size.")

    return _create_splitter(chunk_size, chunk_overlap, tokenizer)
