"""Wall-clock and CPU package energy.

RAPL reports the energy drawn by this desktop's CPU package. It is *not* a wearable's
energy budget and the paper never presents it as one; it is reported so the compute cost
of each policy is on the record, measured rather than modelled.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

import config as C


def _read_uj():
    try:
        return int(Path(C.RAPL_PATH).read_text().strip())
    except (OSError, ValueError):
        return None


def rapl_available() -> bool:
    return _read_uj() is not None


@contextmanager
def measured(store: dict, key: str = ""):
    """with measured(d): ...  -> d gains seconds and, if RAPL is readable, joules."""
    e0, t0 = _read_uj(), time.perf_counter()
    try:
        yield store
    finally:
        dt = time.perf_counter() - t0
        e1 = _read_uj()
        p = f"{key}_" if key else ""
        store[f"{p}seconds"] = dt
        if e0 is not None and e1 is not None and e1 >= e0:
            store[f"{p}joules"] = (e1 - e0) / 1e6      # counter wraps are simply dropped
            store[f"{p}watts"] = (e1 - e0) / 1e6 / max(dt, 1e-9)


if __name__ == "__main__":
    import numpy as np

    d = {}
    with measured(d):
        for _ in range(20):
            np.linalg.svd(np.random.rand(300, 300))
    print(f"RAPL available: {rapl_available()}")
    print(d)
