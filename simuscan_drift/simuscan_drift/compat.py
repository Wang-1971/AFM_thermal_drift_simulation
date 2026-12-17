"""Compatibility helpers for restricted execution environments."""

from __future__ import annotations

import importlib
import os
from typing import Any, Iterable, List

SERIAL_ULTRALYTICS_ENV = "SIMUSCAN_DRIFT_SERIAL_ULTRALYTICS"


class SerialPool:
    """Drop-in replacement for Ultralytics' ThreadPool that avoids pipes."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __enter__(self) -> "SerialPool":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        return False

    def map(self, func: Any, iterable: Iterable[Any], *args: Any, **kwargs: Any) -> List[Any]:
        return [func(item) for item in iterable]

    def imap(self, func: Any, iterable: Iterable[Any], *args: Any, **kwargs: Any):
        return map(func, iterable)

    def imap_unordered(self, func: Any, iterable: Iterable[Any], *args: Any, **kwargs: Any):
        return map(func, iterable)

    def close(self) -> None:
        pass

    def join(self) -> None:
        pass

    def terminate(self) -> None:
        pass


def enable_serial_ultralytics(force: bool = False) -> bool:
    """Replace Ultralytics' data-pool ThreadPool with SerialPool when requested."""
    if not force:
        value = os.environ.get(SERIAL_ULTRALYTICS_ENV, "").strip().lower()
        if value not in ("1", "true", "yes", "on"):
            return False
    patched = False
    for module_name in (
        "ultralytics.data.base",
        "ultralytics.data.dataset",
        "ultralytics.data.loaders",
    ):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        if hasattr(module, "ThreadPool"):
            module.ThreadPool = SerialPool
            patched = True
    return patched
