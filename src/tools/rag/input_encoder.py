"""Encode questions for comparison with stored document encodings."""

import numpy as np
from numpy.typing import NDArray

from src.utils.encoder_model import DEFAULT_MODEL_NAME, get_encoder
from src.utils.splitter_model import get_splitter


def encode_question(
    question: str,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 32,
) -> NDArray[np.float32]:
    """Encode a question, splitting only when it exceeds the encoder token limit.

    Use the shared encoder and its tokenizer to measure the full input, including
    special tokens. Oversized inputs use the shared tokenizer-aware splitter,
    with a target overlap of 20% of the token budget, capped at 32 tokens.

    Args:
        question: Nonblank question text.
        model_name: Same encoder model used for the module's document encodings.
        batch_size: Number of question chunks encoded per batch.

    Returns:
        Normalized, C-contiguous float32 encodings in question-chunk order.
        Shape is (1, dimensions) for an input within the token limit, or
        (number of chunks, dimensions) for a longer input. Chunks are not averaged.

    Raises:
        ValueError: If the question is blank, batch size is not positive, or the
            encoder's token limit cannot accommodate the question chunks.
        OSError: If the encoder cannot be downloaded or loaded.
    """
    if not question.strip():
        raise ValueError("Question must contain nonblank text.")
    if batch_size <= 0:
        raise ValueError("Encoding batch size must be greater than zero.")

    model = get_encoder(model_name)
    token_limit = model.max_seq_length

    if token_limit is None or token_limit <= 0:
        raise ValueError("Encoder must define a positive input token limit.")

    # Use model's own tokenizer to measure the question, including special tokens. Split only if necessary.
    tokenizer = model.tokenizer
    chunks = [question]
    encodings = tokenizer.encode(question, truncation=False)

    if len(encodings) > token_limit:
        token_budget = token_limit - tokenizer.num_special_tokens_to_add(pair=False)

        if token_budget <= 0:
            raise ValueError("Encoder token limit leaves no room for question text.")

        splitter = get_splitter(
            token_budget,
            min(32, token_budget // 5),
            tokenizer=tokenizer,
        )

        chunks = splitter.split_text(question)

        if not chunks:
            raise ValueError("No question chunks were produced by the splitter.")

        for chunk in chunks:
            chunk_tokens = tokenizer.encode(chunk, truncation=False)

            if len(chunk_tokens) > token_limit:
                raise ValueError(
                    "A question chunk still exceeds the encoder's input token limit."
                )

    encodings = model.encode(
        chunks,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.ascontiguousarray(encodings, dtype=np.float32)
