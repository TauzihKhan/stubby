# Commands

Commands coordinate application workflows for the CLI and Python callers.

## Boundaries

Upload owns ingestion and store updates. Ask is the agent entry point and currently delegates to `src.tools.rag.module_qa_tool`. Ask owns its public response types (`AskResponse` and `SourceReference`) in `ask/dataclasses.py`. The RAG tool owns question preparation, retrieval and answering. Both use shared infrastructure for text processing and encoding.

## Data flow

- Upload takes a module and source directory, copies PDFs and rebuilds the module store from its raw materials.
- Ask forwards the question, module, local model, modes and match limit to the RAG tool and returns its response unchanged. Tool selection and an agent execution loop are not implemented yet.
