# Stubby

Stubby is an agentic retrieval-augmented generation (RAG) study assistant for university modules, built as a learning and portfolio project.

University modules often have their own assumptions, conventions and expected methods. Stubby aims to ground AI-generated answers in module-specific lecture materials, retrieving relevant passages without loading entire document collections into the model's context.

## Planned features

- Module-specific PDF ingestion and vector search using FAISS and local encodings.
- Teacher mode for concept explanations, questions and homework assistance.
- Support for local Ollama models, with supplementary web search.
- Python API and command-line interface.
- Mathematical and visual lecture content extraction, with future multimodal question inputs.
- Future Note Taker and Exam Prep modes.

## Development status

Stubby is under active development. Development starts with basic multi-module RAG using text-based lecture ingestion and direct question answering. The second milestone adds an agent loop and tools, and the third adds multimodal knowledge base ingestion.

The project's technology stack includes Python, LangChain, FAISS, Sentence Transformers and PyMuPDF.

## Dependencies

Install into the project's virtual environment:

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

The requirements select CPU-only PyTorch for the Intel development machine,
avoiding unused NVIDIA/CUDA dependencies. Local text encoding runs on the CPU.
