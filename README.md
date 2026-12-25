# Stubby

Stubby is a retrieval-augmented generation (RAG) study assistant for university modules, built as a learning and portfolio project. The current implementation is a basic text-based RAG pipeline; agentic behaviour is planned.

University modules often have their own assumptions, conventions and expected methods. Stubby aims to ground AI-generated answers in module-specific lecture materials, retrieving relevant passages without loading entire document collections into the model's context.

## Available now

- Upload text-based PDFs into separate module knowledge bases.
- Extract page text, split it into overlapping chunks and encode it locally with Sentence Transformers.
- Persist vectors in FAISS alongside chunk text and filename/page metadata.
- Retrieve module passages and answer one question at a time through local Ollama.
- Use the Python API or CLI and inspect the retrieved source filenames and pages.

## Development status

The Milestone 1 upload, retrieval and direct generation workflows are implemented, including the API and CLI. Initial testing identified weaknesses in filename targeting and multi-part question coverage; see the [evaluation notes](evals/README.md). Broader testing and systematic quality evaluation remain pending.

Milestone 2 plans an agent loop, Teacher guidance and tools such as web search. Milestone 3 plans mathematical and visual lecture content extraction. Note Taker, Exam Prep and multimodal question inputs are later work. The accepted `teacher` selection currently uses the basic RAG workflow without mode-specific guidance or tools.

The project's technology stack includes Python, LangChain, FAISS, Sentence Transformers and PyMuPDF.

## Dependencies

From the project directory, create a virtual environment if needed and install dependencies:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

The requirements select CPU-only PyTorch for the Intel development machine,
avoiding unused NVIDIA/CUDA dependencies. Local text encoding runs on the CPU.

The encoder is `sentence-transformers/all-MiniLM-L6-v2`. Its weights download on first use unless already cached. Answer generation separately requires a running local Ollama service with the requested chat model available, for example `llama3`. Upload does not use Ollama or require LLM credentials.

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

Ask requires both raw PDFs and a complete existing store. It encodes the question, retrieves up to five chunks per question chunk and sends the original question with deduplicated passages to Ollama. It prints the answer followed by unique filename/page references under `Sources:`. These references identify supplied evidence; they do not verify the model's claims or citations. Ask never rebuilds the store or checks whether raw files have changed; upload again to refresh it.

Only the basic Teacher selection is accepted, with or without `--teacher`. The CLI advertises `--exam` and `--notetaker`, but selecting either currently returns an error.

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
    print(response.answer)
    for source in response.sources:
        print(source.filename, source.page)
```

`upload()` returns a boolean for copy success and completion of ingestion; validation or processing errors can raise exceptions. `ask()` returns an `AskResponse` with answer text and `SourceReference` objects. `k` is a Python-only option. See the [public interface](project/cli_interface.md) for signatures, validation and exit statuses.

## Following the project

I'm building Stubby incrementally to understand each stage of RAG through code review and observation. The [project context](project/context/ABOUT.md), [implemented feature map](project/context/APP-MAP.md), [Milestone 1 scope](project/milestones/MILESTONE1.md) and [devlog](project/milestones/MILESTONE1-DEVLOG.md) describe that learning process. The `project/` directory is currently local and ignored by Git, so those links resolve in the owner's workspace rather than a tracked checkout.

For manual verification, use a disposable module with known text PDFs, inspect the saved chunk metadata against their pages, repeat upload and compare chunk counts, then ask a question with the local model available. The evaluation notes distinguish reported findings from follow-up checks and results still to be recorded.
