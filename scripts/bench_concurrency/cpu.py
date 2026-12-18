"""CPU time of a bench process (all its threads), so a run shows how much CPU the server, the stub and the load
generator each used, and that the stub and the load generator were not the limit.

Each process records its own cumulative user and system time; the report turns consecutive samples into percent of
one core.
"""

import csv
import resource
import threading
import time
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from types import TracebackType
from typing import Self

CPU_COLUMNS = ("t", "user_s", "system_s")
CPU_INTERVAL_S = 1.0


def cpu_times() -> tuple[float, float]:
    """This process's cumulative user and system CPU seconds."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime, usage.ru_stime


def core_percent(samples: Sequence[tuple[float, float, float]]) -> list[float]:
    """Percent of one core used in each interval between consecutive (t, user_s, system_s) samples."""
    return [
        100 * ((user2 + sys2) - (user1 + sys1)) / (t2 - t1)
        for (t1, user1, sys1), (t2, user2, sys2) in pairwise(samples)
        if t2 > t1
    ]


class CpuRecorder:
    """Writes this process's CPU times to a CSV once a second from a daemon thread, while the block runs."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._record, name="bench-cpu", daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _record(self) -> None:
        with self._path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(CPU_COLUMNS)
            while True:
                user, system = cpu_times()
                writer.writerow((f"{time.time():.3f}", f"{user:.4f}", f"{system:.4f}"))
                file.flush()
                if self._stop.wait(CPU_INTERVAL_S):
                    return
