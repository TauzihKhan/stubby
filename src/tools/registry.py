"""Register study tools here. Their docstrings describe when to use them."""

from src.tools.list_documents import list_documents
from src.tools.rag import answer_module_question

TOOLS = {tool.name: tool for tool in (answer_module_question, list_documents)}
