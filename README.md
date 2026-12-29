# Stubby

Stubby is a agentic retrieval-augmented generation (RAG) study assistant for university modules, built as a learning and portfolio project.

University modules often have their own assumptions, conventions and expected methods. Stubby aims to ground AI-generated answers in module-specific lecture materials, retrieving relevant passages without loading entire document collections into the model's context.

Check out my [DevLog](https://docs.google.com/document/d/1GTspdFaBajM4PFVr2zdZjWyDpqPDOsNn4Q4IP7UhA48/edit?usp=sharing).

## Dependencies

From the project directory, create a virtual environment if needed and install dependencies:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

The requirements select CPU-only PyTorch for the Intel development machine,
avoiding unused NVIDIA/CUDA dependencies.

To run the local models ensure u have them downloaded and the Ollama server running
```bash
ollama serve
ollama pull mistral
```

## Upload and ask

Run these commands from the project directory with the environment active and your text-based PDFs in any directory initially, in this example './lectures':

```bash
python main.py --help
python main.py upload --help
python main.py ask --help

python main.py upload --module CS2040 ./lectures
python main.py ask --module CS2040 --model llama3 \
  "Explain binary search according to this module."
```
