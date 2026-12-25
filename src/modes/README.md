# Modes

Modes describe how the agent should approach a study task and which tools it may use. A mode can share capabilities with other modes.

## Boundaries

Modes own behavioural guidance and allowed-tool selection. The harness manages execution. Tools own the operations themselves. Creating exam questions is a tool capability independent of how a user selects a mode.

## Data flow

The selected mode supplies guidance and allowed tools to the harness. The agent uses those instructions and tool results to decide what to do next.
