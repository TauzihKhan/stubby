"""Shared local text encoder, initialized on first use."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _load_encoder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def get_encoder(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
    """Reuse the encoder for the most recently requested model in this process.

    The first call loads the model. Calls with the same model name reuse that
    instance; selecting another model replaces the cached instance.
    """
    return _load_encoder(model_name)
