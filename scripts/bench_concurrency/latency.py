"""The fake LLM's latency: a lognormal fixed by its median and its 95th percentile."""

import math
import random
from dataclasses import dataclass
from typing import Literal

# The standard normal's 95th percentile.
Z_95 = 1.6448536269514722

LatencyName = Literal["short", "long"]


@dataclass(frozen=True)
class LatencyProfile:
    median_s: float
    p95_s: float

    def __post_init__(self) -> None:
        if not 0 < self.median_s < self.p95_s:
            raise ValueError(f"need 0 < median < p95, got {self.median_s} and {self.p95_s}")

    @property
    def mu(self) -> float:
        return math.log(self.median_s)

    @property
    def sigma(self) -> float:
        return math.log(self.p95_s / self.median_s) / Z_95

    def draw(self, rng: random.Random) -> float:
        return rng.lognormvariate(self.mu, self.sigma)


PROFILES: dict[LatencyName, LatencyProfile] = {
    "short": LatencyProfile(median_s=1.5, p95_s=3.0),
    "long": LatencyProfile(median_s=12.0, p95_s=30.0),
}
