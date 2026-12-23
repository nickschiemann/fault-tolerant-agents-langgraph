"""The worker boundary: a per-attempt time limit that really stops the caller waiting."""

from __future__ import annotations

import threading
from typing import Callable, TypeVar

T = TypeVar("T")


class WorkerTimeout(TimeoutError):
    """One attempt did not finish inside its time budget."""


class InjectedFault(RuntimeError):
    """A failure injected on purpose by a demo scenario."""


def call_with_timeout(fn: Callable[[], T], timeout: float) -> T:
    """Run ``fn`` in a daemon thread and stop waiting after ``timeout`` seconds.

    Python cannot kill a thread. If ``fn`` is blocked (a socket read, a sleep),
    the thread keeps running in the background until it returns, but the caller
    is released on time. Being a daemon, the thread never keeps the process alive.
    ``ThreadPoolExecutor`` is deliberately not used: its context manager and
    interpreter-exit hook would wait for the hung call.
    """
    done = threading.Event()
    box: dict = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # re-raised in the calling thread below
            box["error"] = exc
        finally:
            done.set()

    threading.Thread(target=target, name="worker-attempt", daemon=True).start()
    if not done.wait(timeout):
        raise WorkerTimeout(f"timeout after {timeout:.1f}s")
    if "error" in box:
        raise box["error"]
    return box["value"]
