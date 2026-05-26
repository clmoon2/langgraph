"""Regression test for gh-7780: interrupt() in a loop replayed stale values."""

from typing import Any

import pytest
from typing_extensions import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class FormState(TypedDict):
    age: int | None


def test_interrupt_in_loop_uses_latest_resume() -> None:
    """A loop that re-enters interrupt() at the same source line should
    consume each resume value once, in the order they were supplied. The
    bug was that interrupt() used a single positional queue keyed by
    call-count, so re-entering the same site replayed the next stored
    value instead of the freshly resumed one.
    """

    seen_answers: list[Any] = []

    def get_age_node(state: FormState) -> dict[str, int]:
        prompt: Any = "What is your age?"
        while True:
            answer = interrupt(prompt)
            seen_answers.append(answer)
            if isinstance(answer, int) and answer > 0:
                return {"age": answer}
            prompt = f"{answer!r} is not a valid age."

    builder = StateGraph(FormState)
    builder.add_node("collect_age", get_age_node)
    builder.add_edge(START, "collect_age")
    builder.add_edge("collect_age", END)

    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "form-1"}}

    first = graph.invoke({"age": None}, config=config)
    assert first["__interrupt__"]

    # Supply several invalid resumes, then a valid one. Each invoke
    # should re-prompt with the latest value.
    for invalid in ["-1", "-2", "-3"]:
        retry = graph.invoke(Command(resume=invalid), config=config)
        # The most recently seen answer should be the one we just resumed
        # with, not a stale earlier value.
        assert seen_answers[-1] == invalid, (
            f"after resume={invalid!r}, the loop saw {seen_answers[-1]!r} "
            f"(full history: {seen_answers})"
        )
        assert retry["__interrupt__"]

    final = graph.invoke(Command(resume=30), config=config)
    assert final["age"] == 30
    assert seen_answers[-1] == 30


def test_interrupt_distinct_sites_keep_separate_queues() -> None:
    """Two interrupt() calls at different source lines should each have
    their own resume queue rather than sharing a single positional one.
    """

    class S(TypedDict):
        a: Any
        b: Any

    def node(state: S) -> dict[str, Any]:
        first = interrupt("first?")
        second = interrupt("second?")
        return {"a": first, "b": second}

    builder = StateGraph(S)
    builder.add_node("n", node)
    builder.add_edge(START, "n")
    builder.add_edge("n", END)

    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "sites-1"}}

    graph.invoke({"a": None, "b": None}, config=config)
    graph.invoke(Command(resume="A"), config=config)
    final = graph.invoke(Command(resume="B"), config=config)

    assert final["a"] == "A"
    assert final["b"] == "B"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
