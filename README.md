# Stubby

Stubby is a retrieval-augmented generation (RAG) study assistant for university modules, built as a learning and portfolio project. The multi-module text RAG baseline is complete. I’m now building the agent execution loop and harness.

University modules often have their own assumptions, conventions and expected methods. Stubby aims to ground AI-generated answers in module-specific lecture materials, retrieving relevant passages without loading entire document collections into the model's context.

## Available now

- Upload text-based PDFs into separate module knowledge bases.
- Extract page text, split it into overlapping chunks and encode it locally with Sentence Transformers.
- Persist vectors in FAISS alongside chunk text and filename/page metadata.
- Retrieve module passages and answer one question at a time through local Ollama.
- Use the Python API or CLI and inspect the retrieved source filenames and pages.

## Roadmap

| Milestone | Status | Scope |
| --- | --- | --- |
| 1. Multi-module RAG | Complete | Upload text-based PDFs, select a module and ask questions with page references. |
| 2. Agentic RAG | Current | Build the execution loop and harness for a knowledge base query tool and an exam question set creator. A bonus external tool is optional. |
| 3. Multimodal source PDFs | Planned | Make equations, diagrams, graphs and tables searchable alongside the surrounding lecture text. |

The [evaluation notes](evals/README.md) describe two early failures that motivated filename filtering and query planning. Broader evaluation is ongoing work.

## Dependencies

From the project directory, create a virtual environment if needed and install dependencies:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

The requirements select CPU-only PyTorch for the Intel development machine,
avoiding unused NVIDIA/CUDA dependencies. Local text encoding runs on the CPU.

The encoder is `sentence-transformers/all-MiniLM-L6-v2`. Its weights download on first use unless already cached. Question planning and answer generation require a running local Ollama service with the requested chat model available, for example `llama3`. Upload does not use Ollama or require LLM credentials.

## Upload and ask

Run these commands from the project directory with the environment active and your text-based PDFs in `./lectures`:

```bash
python main.py --help
python main.py upload --help
python main.py ask --help

python main.py upload --module CS2040 ./lectures
python main.py ask --module CS2040 --model llama3 \
  "Explain binary search according to this module."
```

Upload copies immediate PDF files into `data/CS2040/raw/`, preserving the originals. It extracts and encodes all PDFs currently in that raw directory, then replaces `store/index.faiss` and `store/documents.json`. Repeating an upload rebuilds the snapshot rather than appending chunks. Matching filenames are overwritten; raw PDFs absent from a later source directory remain in the module. Nested directories and non-PDF files are skipped. Scanned PDFs without extractable text are rejected; there is no OCR.

The Q&A tool requires both raw PDFs and a complete existing store. The selected Ollama model must support tool calling. It can call the module Q&A tool, inspect the results, search again and finish within five model turns, with the fifth reserved for a final response without tools. The Q&A tool uses fixed local model `mistral` to ask for clarification or produce up to five focused queries. Stubby retrieves up to five matches per query chunk by default, respecting named PDF constraints, then sends the original question and grouped evidence to Ollama. When clarification is needed, resubmit the question with the missing details. Otherwise, Stubby prints the answer followed by unique filename/page references under `Sources:`. These references identify supplied evidence; they do not verify the model's claims or citations. Ask never rebuilds the store or checks whether raw files have changed; upload again to refresh it.


## Python API

```python
from pathlib import Path

from src.commands.ask import ask
from src.commands.upload import upload

if upload(module="CS2040", source_dir=Path("./lectures")):
    response = ask(
        question="Explain binary search according to this module.",
        module="CS2040",
        model="llama3",
        k=5,
    )
    print(response.clarification or response.answer)
    for source in response.sources:
        print(source.filename, source.page)
```

`upload()` returns a boolean for copy success and completion of ingestion; validation or processing errors can raise exceptions. `ask()` returns an `AskResponse` with answer text and `SourceReference` objects. `k` is a Python-only option. See the [public interface](project/cli_interface.md) for signatures, validation and exit statuses.

## Following the project

I'm building Stubby incrementally to learn how each stage of RAG works. To follow along, try the same question against two modules, compare the references with the lecture pages and review the [evaluation notes](evals/README.md).
