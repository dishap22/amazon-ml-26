"""Timestamped stage logging for the long-running scripts.

Every line is flushed at once, so it shows up live even when stdout is a pipe
(as it is under the Kaggle notebook's ``run`` helper), and carries the process
memory so an out-of-memory kill can be traced to the stage that caused it.
"""

from __future__ import annotations

import time

_STARTED = time.perf_counter()


def _rss_gb() -> float | None:
    """Current resident memory in GB, or None where /proc is unavailable."""
    try:
        with open("/proc/self/statm") as handle:
            pages = int(handle.read().split()[1])
    except (OSError, ValueError, IndexError):
        return None
    import os

    return pages * os.sysconf("SC_PAGE_SIZE") / 1e9


def log(message: str) -> None:
    elapsed = time.perf_counter() - _STARTED
    rss = _rss_gb()
    memory = f" rss {rss:.1f}GB" if rss is not None else ""
    print(f"[{time.strftime('%H:%M:%S')} +{elapsed:6.0f}s{memory}] {message}", flush=True)
