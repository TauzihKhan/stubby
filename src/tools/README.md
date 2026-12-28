# Tools

Tools give the agent operations it can call during a study task. Milestone 2 centres on querying the selected module's knowledge base and creating exam question sets.

## Boundaries

Each tool owns its inputs, operation and results. The execution harness controls which tools are available and when the loop stops. Module retrieval stays within the selected module.

## Data flow

The harness passes a focused query and module context to retrieval. Retrieved passages and their source references return to the agent, which can use that evidence to answer a question or request a practice set. The question set creator returns the generated questions to the loop.

## Current RAG tool

`rag/_module_qa_tool` (imported from `src.tools.rag`) exposes the existing fixed
RAG workflow. It validates the request and module store, plans focused queries,
encodes them, retrieves matches and generates an answer. It returns `AskResponse`
with an answer and source references, or a clarification request. The response
types are defined in `src.commands.ask.dataclasses` and remain importable from
`src.commands.ask`. Its helper
modules live alongside its entry point in `rag/`.

The ask execution loop calls the `answer_module_question` wrapper. The tool retains the
existing planning and answer generation steps; a retrieval-only result interface and additional tools are separate increments.

`answer_module_question` is the LangChain `@tool` wrapper clients can bind or
invoke with a dictionary of arguments. Its docstring supplies the tool description
and argument descriptions. It calls `_module_qa_tool` and returns plain text: the
answer followed by a Sources list, or a labelled clarification question. The
ask loop receives the typed response as a LangChain artifact alongside model-facing
text. Dictionary `.invoke()` calls still return plain text. The tool accepts
`question`, `module` and optional `k`; its local model is fixed by `RAG_MODEL_NAME`
(currently `mistral`). Model and mode selection are not tool arguments.

## Module search scaffold

`module_search` in `module_search.py` accepts a question and returns plain text
with one fixed module (`CS2040`) and an explanation of the placeholder selection. It does not match the question or inspect module data.
The scaffold is available for direct invocation and is not currently registered
with the execution loop. The result does not change the caller's selected module.
