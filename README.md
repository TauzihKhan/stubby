# Stubby

Stubby is an agentic retrieval-augmented generation (RAG) study assistant for university modules, built as a learning and portfolio project.

University modules often have their own assumptions, conventions and expected methods. Stubby aims to ground AI-generated answers in module-specific lecture materials, retrieving relevant passages without loading entire document collections into the model's context.

## Planned features

- Module-specific PDF ingestion and vector search using FAISS and local embeddings.
- Teacher toolset for concept explanations, questions and homework assistance.
- Support for local Ollama and OpenAI-hosted models, with supplementary web search.
- Python API and command-line interface.
- Mathematical and visual lecture content extraction, with future multimodal question inputs.
- Future Note Taker and Exam Prep toolsets.

## Development status

Stubby is under active development. The first milestone focuses on learning and building a reliable ingestion and vector retrieval pipeline, including mathematical and visual lecture content. The Teacher MVP follows in the second milestone.

The project's technology stack includes Python, LangChain, FAISS, Sentence Transformers and PyMuPDF.
