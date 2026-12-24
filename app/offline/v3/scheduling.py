"""Experimental request scheduler and stage timing."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from copy import copy
from threading import Lock
from time import perf_counter

_POOL = ThreadPoolExecutor(max_workers=50)
_ACTIVE = 0
_LOCK = Lock()
TRACE = ContextVar("v3_trace", default=None)


@contextmanager
def timed(name):
    start = perf_counter()
    try:
        yield
    finally:
        trace = TRACE.get()
        if trace is not None:
            trace.setdefault("stages", []).append(dict(stage=name, seconds=perf_counter()-start))


def parallel_map(jobs, run, stage):
    trace = TRACE.get()
    def submit(job):
        queued = perf_counter()
        context = copy_context()
        def work():
            global _ACTIVE
            started = perf_counter()
            with _LOCK:
                _ACTIVE += 1
                if trace is not None:
                    trace["peak_concurrency"] = max(trace.get("peak_concurrency", 0), _ACTIVE)
            try:
                return context.run(run, job)
            finally:
                with _LOCK:
                    _ACTIVE -= 1
                    if trace is not None:
                        trace.setdefault("scheduling", []).append(dict(
                            stage=stage, queue_seconds=started-queued,
                            dispatched_at=started-trace.get("origin",started),
                            worker_seconds=perf_counter()-started))
        return _POOL.submit(work)
    with timed(stage):
        futures = [submit(job) for job in jobs]
        return [future.result() for future in futures]


def isolated(client):
    return copy(client)
def dispatch_request(dispatch, *args, **kwargs):
    """Measure in-flight dispatches separately from scheduled worker jobs."""
    trace = TRACE.get()
    if trace is None:
        return dispatch(*args, **kwargs)
    start = perf_counter()
    with _LOCK:
        active = trace.get("_active_requests", 0) + 1
        trace["_active_requests"] = active
        trace["peak_in_flight_dispatches"] = max(trace.get("peak_in_flight_dispatches", 0), active)
    try:
        return dispatch(*args, **kwargs)
    finally:
        with _LOCK:
            trace["_active_requests"] -= 1
            trace.setdefault("dispatches", []).append(dict(
                role=kwargs.get("operation"), seconds=perf_counter()-start))
