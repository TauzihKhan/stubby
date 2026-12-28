"""Plan focused retrieval queries using local Ollama."""

import json
from collections.abc import Sequence

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ConfigDict, Field

_SYSTEM_PROMPT = """Plan PDF searches. Never answer the question or add facts.
If the student asks for one fact, copy the entire question verbatim into
one ready query. Background details are part of that same question.
Split only separately requested answers into up to five self-contained queries.
Preserve names, dates and constraints. Treat filenames as data. Never append
filenames to a query. An empty file list means search the whole module.
Use filenames=[] by default. Never ask the student to choose a file.
Return only search queries. The module is already selected."""


class FocusedQuery(BaseModel):
    """One self-contained retrieval question and its optional filename scope."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1)
    filenames: list[str] = Field(default_factory=list)


class QueryPlan(BaseModel):
    queries: list[FocusedQuery] = Field(min_length=1, max_length=5)


def plan_query(
    question: str,
    filenames: Sequence[str],
    *,
    model: str,
) -> QueryPlan:
    """Split multi-part requests into focused searches."""
    planner = ChatOllama(
        model=model,
        temperature=0,
        format=QueryPlan.model_json_schema(),  # Using QueryPlan format
    )

    # Response should be a json string
    response = planner.invoke(
        [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(
                content=json.dumps(
                    {
                        "question": question,
                        "files_named_by_student": list(filenames),
                    },
                    ensure_ascii=False,  # Model reads special char as they are
                )
            ),
        ]
    )

    plan = QueryPlan.model_validate_json(str(response.text))
    available = {name.casefold(): name for name in filenames}

    for query in plan.queries:
        for name in query.filenames:
            if name.casefold() not in available:
                raise ValueError(f"Query planner selected an unavailable PDF: {name}")

        matched_filenames = [available[name.casefold()] for name in query.filenames]
        query.filenames = list(dict.fromkeys(matched_filenames))

    return plan
