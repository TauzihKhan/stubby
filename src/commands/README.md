# Commands

Commands translate public requests into application workflows. They coordinate the steps needed to fulfil an operation and return its result to the caller.

## Boundaries

Upload owns document ingestion and store updates. Ask owns question preparation, retrieval and direct answer generation. Commands delegate reusable splitting and encoder loading to shared utilities. Mode-specific agent behaviour is planned for Milestone 2.

## Data flow

- `upload()` copies immediate source PDFs to the module's raw directory, extracts native text from all raw PDFs, chunks each page and encodes the chunks. It replaces the complete FAISS/JSON snapshot while preserving the row-to-document mapping and encoder settings. Existing raw files remain unless replaced or explicitly removed.
- `ask()` validates inputs and requires raw PDFs plus both store artifacts before model loading. It loads the store, encodes the question and reconstructs the stored vectors. Matrix scoring and heap selection return top-k row/score pairs for each question chunk; this path does not use FAISS search.
- Explicit PDF names in the question filter candidate rows before scoring. Filtering preserves original store row indices for generation and source references. Unknown named PDFs fail before question encoding; questions without filenames search the whole module.
- `generate_answer()` receives the original question, stored documents and matches. It deduplicates document rows, labels their passages with filenames/pages and invokes `ChatOllama`. Ask returns the answer and unique retrieved filename/page references as `AskResponse` and `SourceReference` objects.

The `ask()` Python operation coordinates that workflow. It requires uploaded PDFs
and an existing vector store, then returns answer text with unique retrieved
filename/page references. Missing materials or store artifacts produce an error
instructing the caller to upload first. Store creation and updates belong to upload.
Answer generation uses local Ollama models, selected through the `model` argument.
There is no hosted provider path. The basic Teacher selection is accepted without
loading mode guidance or tools; other modes are rejected. Ask does not check raw
file changes or write artifacts. Source references identify supplied evidence,
not verified citations. See `project/cli_interface.md` for the public contract
and `project/context/APP-MAP.md` for observable verification steps. Testing and
evaluation remain pending.
