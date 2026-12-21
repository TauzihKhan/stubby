# Utilities

Utilities provide reusable infrastructure for commands and tools, including text splitting and encoding.

## Boundaries

Shared processing and resource management belong here. Commands and tools own their application-specific workflows, and modes own agent behaviour.

## Data flow

Callers supply data and configuration to the shared infrastructure. Utilities return processed data or reusable resources for the caller's next step. Document and query encoding use compatible settings so their vectors can be compared.
