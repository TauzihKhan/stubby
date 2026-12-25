# Tools

Tools give the agent operations it can call during a study task. Milestone 2 centres on querying the selected module's knowledge base and creating exam question sets.

## Boundaries

Each tool owns its inputs, operation and results. The execution harness controls which tools are available and when the loop stops. Module retrieval stays within the selected module.

## Data flow

The harness passes a focused query and module context to retrieval. Retrieved passages and their source references return to the agent, which can use that evidence to answer a question or request a practice set. The question set creator returns the generated questions to the loop.
