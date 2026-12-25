# Commands

Commands coordinate application workflows for the CLI and Python callers.

## Boundaries

Upload owns ingestion and store updates. Ask owns question preparation, retrieval and answering. Both use shared infrastructure for text processing and encoding.

## Data flow

- Upload takes a module and source directory, copies PDFs and rebuilds the module store from its raw materials.
- Ask takes a question, module and local model. It checks the existing store, then requests clarification or retrieves evidence for focused queries and generates an answer with source references.
