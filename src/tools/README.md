# Tools

Tools give the agent reusable operations it can call while working on a study task.

## Boundaries

Each tool defines the inputs it needs and the result it produces. The execution
harness decides which tools are available, supplies the selected module and
controls when the loop stops. Tools keep their searches within that module.

## Data flow

The harness passes a request and the relevant context to a tool. The tool
returns information the agent can use to decide its next step. When a result
includes source references, the harness carries them forward to the caller.
