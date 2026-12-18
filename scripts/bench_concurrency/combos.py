"""The combinations the plan in issue #69 fixes: stage 1 (today's settings), stage 2 (other providers) and the
time-limit run."""

from dataclasses import dataclass
from typing import Literal

from scripts.bench_concurrency.latency import LatencyName

Stage = Literal["stage1", "stage1-raised", "stage2", "timelimit"]
STAGES: tuple[Stage, ...] = ("stage1", "stage1-raised", "stage2", "timelimit")

# Stages 1 and 2: high enough that queueing for the LLM slots alone cannot reach it, so a 504 there is a stack
# problem. The time-limit run uses a short limit on purpose.
DEFAULT_TIME_LIMIT_S = 900.0
TIME_LIMIT_RUN_S = 5.0
# Every client calls as one member of one org.
ORGS = 1


@dataclass(frozen=True)
class Combination:
    """One point of the matrix. The per-org LLM limit equals the per-key limit, so with the bench's single org the
    per-key limit is the one that binds, not the per-org default of 4."""

    stage: Stage
    latency: LatencyName
    per_key: int
    threads: int
    pool: int
    clients: int
    time_limit_s: float = DEFAULT_TIME_LIMIT_S

    @property
    def per_org(self) -> int:
        return self.per_key

    @property
    def name(self) -> str:
        base = f"{self.stage}-{self.latency}-k{self.per_key}-t{self.threads}-p{self.pool}-c{self.clients}"
        return base if self.time_limit_s == DEFAULT_TIME_LIMIT_S else f"{base}-tl{self.time_limit_s:g}"


STAGE1: tuple[Combination, ...] = tuple(
    Combination("stage1", latency, per_key=8, threads=40, pool=10, clients=clients)
    for latency in ("short", "long")
    for clients in (20, 80, 200)
)

# Stage 1 again with the thread limit raised, everything else unchanged: the plan allows raising the thread limit
# where needed, and stage 1 at 40 threads fails only on threads.
RAISED_THREADS = 200
STAGE1_RAISED: tuple[Combination, ...] = tuple(
    Combination("stage1-raised", c.latency, per_key=c.per_key, threads=RAISED_THREADS, pool=c.pool, clients=c.clients)
    for c in STAGE1
)

STAGE2: tuple[Combination, ...] = tuple(
    Combination("stage2", "long", per_key=per_key, threads=threads, pool=pool, clients=clients)
    for per_key in (32, 128)
    for threads in (40, 200)
    for pool in (10, 30)
    for clients in (80, 200)
)

# Today's settings at the steady target load, so the 504s come from the time limit, not from a flood.
TIME_LIMIT: tuple[Combination, ...] = (
    Combination("timelimit", "long", per_key=8, threads=40, pool=10, clients=20, time_limit_s=TIME_LIMIT_RUN_S),
)

MATRIX: dict[Stage, tuple[Combination, ...]] = {
    "stage1": STAGE1,
    "stage1-raised": STAGE1_RAISED,
    "stage2": STAGE2,
    "timelimit": TIME_LIMIT,
}


def by_name(name: str) -> Combination:
    for combos in MATRIX.values():
        for combo in combos:
            if combo.name == name:
                return combo
    raise KeyError(f"no combination named {name!r}")
