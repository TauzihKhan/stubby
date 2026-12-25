## AI engineering principles

I use short directory guides to explain responsibilities and a feature map to record what a user can actually do. Each increment gives me something small enough to review and explain.

## Building Stubby

I completed multi-module text RAG in Milestone 1. I can choose a university module, upload lecture PDFs and ask questions against its own knowledge base. My [evaluation notes](evals/README.md) cover the first retrieval issues I encountered.

I'm now working on the agent execution loop and harness. The two main tools will query the module knowledge base and create exam question sets. I may add a bonus external tool.

Milestone 3 will focus on what gets lost when converting source PDFs into a knowledge base, especially equations, diagrams and graphs that carry meaning alongside text.
