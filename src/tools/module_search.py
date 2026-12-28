"""Scaffold for identifying the module relevant to a student's question."""

from langchain.tools import tool


@tool(parse_docstring=True)
def module_search(question: str) -> str:
    """Identify a module for a study question and explain the selection.

    Use this when the question's module is uncertain. This is currently a
    placeholder: it always returns CS2040 and a fixed explanation. It does not
    assess relevance or check whether the module's materials are available.

    Args:
        question: Self-contained question whose relevant module should be found.

    Returns:
        Plain text containing one module identifier and an explanation.
    """
    return (
        "Module: CS2040\n"
        "Explanation: Fixed placeholder selection; question-based module matching "
        "is not implemented yet."
    )
