"""Optional exclusive wall times for nested optimizer stages."""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter


@dataclass
class _Frame:
    sync: Callable[[], None]
    seconds: dict[str, float]
    nested: float = 0.0


_current: ContextVar[_Frame | None] = ContextVar("stage_timer", default=None)


@contextmanager
def stage_timer(sync):
    """Collect named stages, or disable all timing when sync is None."""
    seconds = {}
    token = _current.set(None if sync is None else _Frame(sync, seconds))
    try:
        yield seconds
    finally:
        _current.reset(token)


@contextmanager
def stage(name):
    """Charge each child interval only to its own stage and descendants."""
    parent = _current.get()
    if parent is None:
        yield
        return

    frame = _Frame(parent.sync, parent.seconds)
    frame.sync()
    start = perf_counter()
    token = _current.set(frame)
    try:
        yield
    finally:
        _current.reset(token)
        frame.sync()
        elapsed = perf_counter() - start
        parent.nested += elapsed
        frame.seconds[name] = frame.seconds.get(name, 0.0) + (elapsed - frame.nested)
