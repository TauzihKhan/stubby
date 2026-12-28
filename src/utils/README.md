# Utilities

Utilities provide reusable infrastructure for commands and tools, including text splitting and encoding.

## Boundaries

Shared processing and resource management belong here. Commands and tools own their application-specific workflows; the agent harness owns behavioural guidance.

## Data flow

Callers supply data and configuration to the shared infrastructure. Utilities return processed data or reusable resources for the caller's next step. Document and query encoding use compatible settings so their vectors can be compared.

- `encoder_model.py` lazily loads `sentence-transformers/all-MiniLM-L6-v2` by default. It caches the most recently selected encoder in the current process. Upload and ask use the same model; changing the Ollama chat model does not change the encoder.
- `splitter_model.py` caches the splitter for the most recently requested size, overlap and optional tokenizer. Upload uses character counts (500-character chunks, target 100-character overlap). Question preparation measures the encoder's token limit and uses a tokenizer-aware splitter only for oversized questions, reserving space for special tokens.

Separate CLI invocations start separate processes, so these caches do not persist between commands. Downloaded encoder weights can persist in the model cache. Commands own normalization of encoding outputs, ingestion, store persistence and retrieval; these utilities own shared resource construction.
