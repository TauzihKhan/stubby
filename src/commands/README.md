# Commands

Commands coordinate application workflows for the CLI and Python callers.

## Boundaries

Upload owns ingestion and store updates. Ask owns the five-turn structured
execution loop and its public response types in `ask/dataclasses.py`. Tools own
their operations; shared utilities provide validation, splitting and encoding.

## Data flow

- Upload copies PDFs and rebuilds the module store from its raw materials.
- Ask registers tools by name and supplies their descriptions to the prompt.
  The model uses the fixed `Decision(action, text)` schema. Python rejects unknown
  actions and answers without a completed tool call. Greetings are accepted only
  before tool results. Add compatible tools to the registry without changing
  dispatch branches.
- Each turn supplies the original question and previous results to the model.
  The loop dispatches the chosen action and passes only the declared inputs from
  question text, the selected module and k. Module and k stay under application
  control. The first tool request receives the original question text.
- The available tools are module Q&A and document listing. Listing returns plain
  text without an artifact. Q&A also returns a typed artifact, allowing the loop
  to collect unique source pages. Clarification is an agent action.
- The fifth turn must answer or clarify; no tool runs on that turn. Calls are
  stateless. Tool errors and an exhausted turn limit propagate to the caller.
