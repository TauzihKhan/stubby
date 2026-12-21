# Commands

Commands translate public requests into application workflows. They coordinate the steps needed to fulfil an operation and return its result to the caller.

## Boundaries

Upload owns the document ingestion workflow. Ask owns question preparation and agent invocation. Commands delegate reusable processing to shared infrastructure and mode-specific agent behaviour to the selected mode.

## Data flow

- Upload receives a module identifier and source documents, then coordinates raw file storage, content extraction, chunking, encoding and vector storage.
- Ask receives a module identifier and question, validates the available materials, prepares the question and invokes the agent with the selected mode and module context.
