"""Central logging: console + rotating file, uvicorn/APScheduler capture, uncaught-error hooks."""

from __future__ import annotations

import asyncio
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

# Libraries that log every request/telemetry event at INFO and drown out agent activity.
_NOISY_LOGGERS = ("httpx", "httpcore", "urllib3", "chromadb.telemetry", "posthog", "websockets")


def setup_logging(log_dir: Path, level: str = "INFO") -> Path:
    """Configure root logging to stderr and `<log_dir>/agent.log` (rotating). Returns log path."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "agent.log"
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    formatter = logging.Formatter(LOG_FORMAT)

    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    root.setLevel(numeric_level)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    file_handler = RotatingFileHandler(
        log_path, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    # Make uvicorn's own loggers use the root handlers (so access/error lines reach the file).
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers.clear()
        lg.propagate = True

    def _excepthook(exc_type: type[BaseException], exc: BaseException, tb: Any) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        logging.getLogger("uncaught").critical("Uncaught exception", exc_info=(exc_type, exc, tb))

    sys.excepthook = _excepthook
    return log_path


def install_asyncio_exception_logging(loop: asyncio.AbstractEventLoop) -> None:
    """Log exceptions from fire-and-forget asyncio tasks instead of losing them."""

    def _handler(_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        exc = context.get("exception")
        msg = context.get("message", "asyncio error")
        logging.getLogger("asyncio").error(
            "Unhandled asyncio error: %s", msg, exc_info=exc if exc else None
        )

    loop.set_exception_handler(_handler)
