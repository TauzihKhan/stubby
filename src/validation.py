"""Validate inputs at command and tool boundaries."""


def validate_module(module: str) -> None:
    if not module.strip() or module in {".", ".."} or "/" in module or "\\" in module:
        raise ValueError("Module must be a single directory name.")


def validate_question(question: str, module: str, model: str, k: int) -> None:
    if not question.strip():
        raise ValueError("Question must contain nonblank text.")
    validate_module(module)
    if not model.strip():
        raise ValueError("Chat model name must not be blank.")
    if k <= 0:
        raise ValueError("Number of matches k must be greater than zero.")
