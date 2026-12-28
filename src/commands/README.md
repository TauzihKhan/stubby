# Commands

Commands coordinate application workflows for the CLI and Python callers.

## Boundaries

Upload owns ingestion and store updates. Ask owns a simple, five-turn local model execution loop with tools registered by name. Ask owns its public response types (`AskResponse` and `SourceReference`) in `ask/dataclasses.py`. The RAG tool owns question preparation, retrieval and answering. Both use shared infrastructure for text processing and encoding.

## Data flow

- Upload takes a module and source directory, copies PDFs and rebuilds the module store from its raw materials.
- Ask binds the available tools to the selected Ollama model and keeps request-local message history. It executes requested calls, appends tool results and repeats until a final answer or the five-turn limit. The fifth turn uses the model without bound tools to summarize existing results; no calls from that turn are executed. The selected module and k override model-supplied arguments only for tools declaring those inputs. Unknown tools and processing failures raise errors.
- The module Q&A tool is currently registered; the module search scaffold is not enabled in the loop. Plain tool results are passed back to the model without requiring response artifacts.
- The Q&A tool supplies plain text to the model and a typed response artifact to the loop. Ask collects unique source pages across calls and returns clarification immediately when requested. The tool retains its fixed `mistral` model; the CLI model selects the outer agent.
