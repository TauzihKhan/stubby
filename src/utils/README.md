# Utilities

Utilities give commands and tools a consistent way to validate inputs, split
text and load shared resources.

## Boundaries

Utilities own reusable processing and resource management. Callers decide
when to apply each operation and how to use its result. Keeping the encoder
shared lets ingestion and retrieval produce comparable vectors.

## Data flow

A caller supplies input and any settings needed for the operation. The utility
returns processed data or a reusable resource, or reports a validation error.
The caller coordinates the next step.
