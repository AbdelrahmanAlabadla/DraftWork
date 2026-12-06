from __future__ import annotations

import signal
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterator


class DeadlineExceeded(TimeoutError):
    """Raised when an application operation exceeds its wall-clock deadline."""


# The pipeline already copies context on thread submission. Share an immutable
# absolute bound so waiting for a thread never grants it a fresh timeout.
_expires_at: ContextVar[float | None] = ContextVar("deadline_expires_at", default=None)


def supports_deadlines() -> bool:
    return (
        hasattr(signal, "SIGALRM")
        and hasattr(signal, "setitimer")
        and threading.current_thread() is threading.main_thread()
    )


def remaining_seconds() -> float | None:
    """Seconds left before the nearest active deadline, or None when unbounded."""
    expires_at = _expires_at.get()
    return None if expires_at is None else max(0.0, expires_at - time.monotonic())


def clamp_timeout(timeout: float) -> float:
    """Clamp a per-request timeout so retries cannot outlive the task deadline."""
    remaining = remaining_seconds()
    if remaining is None:
        return float(timeout)
    if remaining <= 0:
        raise DeadlineExceeded("Operation deadline expired")
    return min(float(timeout), remaining)


def check_deadline() -> None:
    if remaining_seconds() == 0:
        raise DeadlineExceeded("Operation deadline expired")


def acquire_before_deadline(semaphore: threading.BoundedSemaphore) -> None:
    check_deadline()
    if not semaphore.acquire(timeout=remaining_seconds()):
        raise DeadlineExceeded("Operation deadline expired while waiting for capacity")


@contextmanager
def deadline_slot(semaphore: threading.BoundedSemaphore) -> Iterator[None]:
    acquire_before_deadline(semaphore)
    try:
        check_deadline()
        yield
    finally:
        semaphore.release()


def sleep_with_deadline(seconds: float) -> None:
    if clamp_timeout(seconds) < seconds:
        raise DeadlineExceeded("Insufficient time left for retry delay")
    time.sleep(seconds)


@contextmanager
def deadline(seconds: float, operation: str) -> Iterator[None]:
    """Bound an operation by wall-clock time.

    When SIGALRM is available in the Linux worker main thread the operation is
    interrupted; otherwise only remaining-time accounting is provided so callers
    can clamp their own request timeouts.
    """
    if seconds <= 0:
        yield
        return

    started = time.monotonic()
    expires_at = started + seconds
    parent = _expires_at.get()
    if parent is not None:
        expires_at = min(expires_at, parent)
    seconds = expires_at - started
    if seconds <= 0:
        raise DeadlineExceeded("Operation deadline expired")
    token = _expires_at.set(expires_at)
    interruptible = supports_deadlines()
    previous_handler = None
    previous_timer = None

    if interruptible:
        previous_handler = signal.getsignal(signal.SIGALRM)
        previous_timer = signal.getitimer(signal.ITIMER_REAL)

        def handle_timeout(_signum, _frame) -> None:
            raise DeadlineExceeded(f"{operation} exceeded {seconds:g} seconds")

        signal.signal(signal.SIGALRM, handle_timeout)
        signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        _expires_at.reset(token)
        if interruptible:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
            previous_delay, previous_interval = previous_timer
            if previous_delay > 0:
                elapsed = time.monotonic() - started
                signal.setitimer(
                    signal.ITIMER_REAL,
                    max(0.000001, previous_delay - elapsed),
                    previous_interval,
                )
