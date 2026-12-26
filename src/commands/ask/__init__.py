"""Agent entry point, currently delegating to the existing RAG workflow."""

from src.commands.ask.dataclasses import AskResponse, SourceReference

__all__ = ["AskResponse", "SourceReference", "ask"]


def ask(
    question: str,
    module: str,
    model: str,
    *,
    k: int = 5,
) -> AskResponse:
    """Currently delegates a module question to the RAG tool.

    Args:
        question: Original question to clarify or answer.
        module: Selected module directory name under data/.
        model: Local Ollama model used for planning and answer generation.
        k: Positive maximum matches per focused query's encoder chunk.

    Returns:
        Answer and source references, or a clarification request.

    Raises:
        ValueError: If inputs, module materials, store or query plan are invalid.
        OSError: If module directories or store files cannot be read.
    """
    from src.tools.rag import module_qa_tool

    return module_qa_tool(question, module, model, k=k)
