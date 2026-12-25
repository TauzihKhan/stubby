# Commands

Commands translate public requests into application workflows. They coordinate the steps needed to fulfil an operation and return its result to the caller.

## Boundaries

Upload owns document ingestion and store updates. Ask owns question preparation, retrieval and direct answer generation. Commands delegate reusable splitting and encoder loading to shared utilities. Mode-specific agent behaviour is planned for Milestone 2.

## Data flow

- `upload()` copies immediate source PDFs to the module's raw directory, extracts native text from all raw PDFs, chunks each page and encodes the chunks. It replaces the complete FAISS/JSON snapshot while preserving the row-to-document mapping and encoder settings. Existing raw files remain unless replaced or explicitly removed.
- `ask()` validates inputs and requires raw PDFs plus both store artifacts before model loading. It loads the store and asks the selected Ollama model to validate clarity and rewrite the question into at most five focused queries. A clarification request returns immediately without question encoding, similarity scoring or answer generation.
- Each ready query has an optional filename scope, validated against indexed files. Explicit filename constraints from the original question bound the planner's available files. Each focused query is encoded and retrieved independently, retaining token-limit splitting as a fallback. Matrix scoring and heap selection return original store row indices; this path does not use FAISS search.
- `generate_answer()` receives the original question, focused queries and their evidence groups. It labels passages with filenames/pages and asks the same Ollama model to address every part. Shared passages remain associated with every relevant part. Ask returns an answer and source references, or a clarification question, through `AskResponse`.

The `ask()` Python operation coordinates that workflow. It requires uploaded PDFs
and an existing vector store, then returns answer text with unique retrieved
filename/page references. Missing materials or store artifacts produce an error
instructing the caller to upload first. Store creation and updates belong to upload.
Answer generation uses local Ollama models, selected through the `model` argument.
Planning and generation use separate calls to the same selected model. Clarification
is stateless: the caller submits a new question including the missing context.
There is no hosted provider path. The basic Teacher selection is accepted without
loading mode guidance or tools; other modes are rejected. Ask does not check raw
file changes or write artifacts. Source references identify supplied evidence,
not verified citations. See `project/cli_interface.md` for the public contract
and `project/context/APP-MAP.md` for observable verification steps. Testing and
evaluation remain pending.
