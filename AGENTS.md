# Stubby

- Stubby is a hands-on learning project. Implement one requested, reviewable increment at a time. Explain the implementation and how to verify it so the owner can learn through observation and review. Read the learning workflow in `project/context/ABOUT.md` before implementation.
- Read `project/context/ABOUT.md` when making product or architecture decisions.
- Read `project/context/APP-MAP.md` when implementing, reviewing or exercising user-facing features. Map implemented features by observable behaviour, entry points, states and verification. Discover current source paths at runtime. Update the map when user-facing behaviour changes. Keep future functionality in milestone specifications.
- Follow `project/context/STANDARDS.md` when writing or reviewing Python code.
- Consult `project/cli_interface.md` for the public Python API and CLI contract.
- Read `project/milestones/MILESTONE1.md` for basic RAG, multi-module text ingestion, retrieval and direct generation. Read `project/milestones/MILESTONE2.md` for agent orchestration, modes and tools. Read `project/milestones/MILESTONE3.md` for multimodal knowledge base ingestion.

- Before working in a source directory, read its guidance README and any more specific README in the target subdirectory. Use `src/commands/README.md` for command orchestration, `src/modes/README.md` for agent guidance and allowed tools, `src/tools/README.md` for shared callable tools, and `src/utils/README.md` for shared infrastructure. Keep nested READMEs focused on purpose, boundaries and data flow. Update them when architectural responsibilities change, and use the application feature map for user-facing behaviour.
