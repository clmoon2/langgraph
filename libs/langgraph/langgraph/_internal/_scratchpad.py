import dataclasses
from collections.abc import Callable
from typing import Any

from langgraph.types import _DC_KWARGS


@dataclasses.dataclass(**_DC_KWARGS)
class PregelScratchpad:
    step: int
    stop: int
    # call
    call_counter: Callable[[], int]
    # interrupt
    interrupt_counter: Callable[[], int]
    get_null_resume: Callable[[bool], Any]
    resume: list[Any]
    # subgraph
    subgraph_counter: Callable[[], int]
    # Per-interrupt-site resume queues (gh-7780). Keyed by
    # (source_filename, source_lineno) of the interrupt() call so the
    # key is stable across checkpoint/restore. Mutated in place even
    # though the dataclass is frozen.
    resume_by_site: dict[tuple[str, int], list[Any]] = dataclasses.field(
        default_factory=dict
    )
    site_visit_counters: dict[tuple[str, int], int] = dataclasses.field(
        default_factory=dict
    )
