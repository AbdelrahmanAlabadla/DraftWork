"""Best-effort PostgreSQL connection-pool lifecycle for evaluation telemetry."""
from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator

from psycopg import Connection, OperationalError
from psycopg_pool import ConnectionPool, PoolTimeout

from app import config
from app.logging_conf import get_logger

logger = get_logger("DATABASE")

_lock = threading.Lock()
_pool: ConnectionPool | None = None


class DatabaseUnavailable(RuntimeError):
    """Raised when evaluation storage has no usable PostgreSQL connection."""


def _connect_kwargs() -> dict[str, object]:
    """Connection options shared by every pooled connection."""
    kwargs: dict[str, object] = {
        "connect_timeout": config.POSTGRES_CONNECT_TIMEOUT_SECONDS,
    }
    if config.POSTGRES_STATEMENT_TIMEOUT_SECONDS > 0:
        kwargs["options"] = (
            f"-c statement_timeout={config.POSTGRES_STATEMENT_TIMEOUT_SECONDS * 1000}"
        )
    return kwargs


def open_pool(*, wait: bool = True) -> bool:
    """Open the shared pool, logging and returning False when PostgreSQL is down."""
    global _pool
    if not config.DATABASE_URL:
        logger.warning("Evaluation database disabled | DATABASE_URL is not configured")
        return False
    with _lock:
        if _pool is None:
            _pool = ConnectionPool(
                conninfo=config.DATABASE_URL,
                min_size=0,
                max_size=config.POSTGRES_POOL_MAX_SIZE,
                timeout=config.POSTGRES_POOL_TIMEOUT_SECONDS,
                open=False,
                kwargs=_connect_kwargs(),
            )
        pool = _pool
    try:
        pool.open(wait=wait, timeout=config.POSTGRES_POOL_TIMEOUT_SECONDS)
        return True
    except Exception as exc:
        logger.warning(
            "Evaluation database connection unavailable | error=%s: %s",
            type(exc).__name__,
            exc,
        )
        return False


def close_pool() -> None:
    global _pool
    with _lock:
        pool, _pool = _pool, None
    if pool is not None:
        pool.close()


@contextmanager
def connection() -> Iterator[Connection]:
    """Yield a pooled connection, retrying pool startup after an earlier outage."""
    if not open_pool(wait=False):
        raise DatabaseUnavailable("DATABASE_URL is not configured or PostgreSQL is unavailable")
    assert _pool is not None
    try:
        with _pool.connection(timeout=config.POSTGRES_POOL_TIMEOUT_SECONDS) as conn:
            yield conn
    except (OperationalError, PoolTimeout) as exc:
        raise DatabaseUnavailable(str(exc)) from exc
