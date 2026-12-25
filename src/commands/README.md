# Commands

Commands translate public requests into application workflows. They coordinate the steps needed to fulfil an operation and return its result to the caller.

## Boundaries

Upload owns the document ingestion workflow. Ask owns question preparation and answer generation. Commands delegate reusable processing to shared infrastructure and mode-specific agent behaviour to the selected mode.

## Data flow

- Upload receives a module identifier and source documents, then coordinates raw file storage, content extraction, chunking, encoding and vector storage.
- Ask preparation encodes the question and matches its encodings against module knowledge. Generation receives the original question, stored documents and selected matches, then supplies their text and source references to the selected chat model.

The `ask()` Python operation coordinates that workflow. It requires uploaded PDFs
and an existing vector store, then returns answer text with unique retrieved
filename/page references. Missing materials or store artifacts produce an error
instructing the caller to upload first. Store creation and updates belong to upload.
Answer generation uses local Ollama models, selected through the `model` argument.
