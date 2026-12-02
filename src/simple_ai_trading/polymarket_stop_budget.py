"""Share the Polymarket Stop deadline across synchronous venue reads."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


class PolymarketStopTimedOut(TimeoutError):
    """Stop ran out of time before a phase obtained its required evidence."""


@dataclass(frozen=True, slots=True)
class _StopReadBudget:
    deadline: float
    monotonic: Callable[[], float]

    def assert_current(self) -> None:
        if self.monotonic() >= self.deadline:
            raise PolymarketStopTimedOut("Polymarket Stop deadline exceeded")


_CURRENT: ContextVar[_StopReadBudget | None] = ContextVar(
    "polymarket_stop_budget", default=None
)


@contextmanager
def stop_read_scope(deadline: float, monotonic: Callable[[], float]) -> Iterator[None]:
    token = _CURRENT.set(_StopReadBudget(deadline, monotonic))
    try:
        yield
    finally:
        _CURRENT.reset(token)


@contextmanager
def budgeted_stop_read(local_deadline: float | None) -> Iterator[float | None]:
    budget = _CURRENT.get()
    if budget is None:
        yield local_deadline
        return
    budget.assert_current()
    deadline = budget.deadline
    if local_deadline is not None:
        deadline = min(deadline, local_deadline)
    try:
        yield deadline
    except Exception:
        budget.assert_current()
        raise
    budget.assert_current()
