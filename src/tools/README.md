# Tools

Tools give the agent operations it can call during a study task. Milestone 2 centres on querying the selected module's knowledge base and creating exam question sets.

## Boundaries

Each tool owns its inputs, operation and results. The execution harness controls which tools are available and when the loop stops. Module retrieval stays within the selected module.

## Data flow

The harness passes a focused query and module context to retrieval. Retrieved passages and their source references return to the agent, which can use that evidence to answer a question or request a practice set. The question set creator returns the generated questions to the loop.

## Current RAG tool

`rag/module_qa_tool` (imported from `src.tools.rag`) exposes the existing fixed
RAG workflow. It validates the request and module store, plans focused queries,
encodes them, retrieves matches and generates an answer. It returns `AskResponse`
with an answer and source references, or a clarification request. The response
types are defined in `src.commands.ask.dataclasses` and remain importable from
`src.commands.ask`. Its helper
modules live alongside its entry point in `rag/`.

The ask command currently calls this function directly. The tool retains the
existing planning and answer generation steps; an agent loop, tool registration
and a retrieval-only result interface are separate increments.
