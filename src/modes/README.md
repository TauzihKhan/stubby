# Modes

This directory currently contains guidance only. Mode prompts, configuration and agent orchestration are planned for Milestone 2 and later increments.

The current ask workflow accepts the basic Teacher selection and performs direct retrieval and local Ollama generation. It does not load guidance or tools from this directory. Exam Prep and Note Taker selections are rejected.

The intended architecture below describes how future modes will approach study tasks. Teacher, Exam Prep and Note Taker will have different goals and may share callable tools.

## Boundaries

A mode owns behavioural guidance and its allowed-tool selection. Shared tool implementations belong to the tool pool. The orchestrator applies the mode configuration when invoking the agent.

## Data flow

The selected mode supplies instructions and allowed tools to the orchestrator. The agent uses those instructions to decide which registered tools to invoke and how to produce its response.
