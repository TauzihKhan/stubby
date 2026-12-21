# Tools

Tools give the agent callable capabilities, such as retrieving module evidence or searching the web. A shared pool allows different study modes to reuse the same functionality.

## Boundaries

Tools own their individual operations and input and output contracts. Modes select which tools are available. Module-specific retrieval uses the selected module's data.

## Data flow

The agent supplies arguments and relevant module context to a registered tool. The tool performs its operation and returns evidence or results for the agent to interpret.
