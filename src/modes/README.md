# Modes

Modes define how the agent approaches a study task. Teacher, Exam Prep and Note Taker have different goals and may share callable tools.

## Boundaries

A mode owns behavioural guidance and its allowed-tool selection. Shared tool implementations belong to the tool pool. The orchestrator applies the mode configuration when invoking the agent.

## Data flow

The selected mode supplies instructions and allowed tools to the orchestrator. The agent uses those instructions to decide which registered tools to invoke and how to produce its response.
