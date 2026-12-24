"""Online placement for one new committed context. Python standard library only.

Inputs are known at dispatch. Callers enforce memory eligibility, avoid wiping
standby states on reset, and supply current predicted service and failure risk.
One incoming primary and at most one other primary may share a GPU.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import math
import json

@dataclass(frozen=True, slots=True)
class Destination:
    node: int
    service_seconds: float        # current queue plus solo or mixed prefill
    exit_probability: float       # over one new context, not the raw 5-minute probability
    occupied: bool                # exclude this request's expiring context
    peer_age_seconds: float | None = None
    staying: bool = False

@dataclass(frozen=True, slots=True)
class Choice:
    node: int
    exceeds_deadline: bool
    exposure_cost: float
    contention_cost: float
    expected_overlap: float

@dataclass(frozen=True, slots=True)
class Placement:
    miss_if_lost: float
    late_per_pair_second: float
    overlap_by_age: tuple[float,...]
    stationary_overlap: float
    horizons: tuple[float,...]

    @classmethod
    def load(cls, file=None):
        raw=json.loads((Path(file)if file else Path(__file__).with_name("calibration.json")).read_bytes())
        return cls(raw['miss_if_lost'],raw['late_per_pair_second'],tuple(raw['overlap_by_age']),
                   raw['stationary_overlap'],tuple(raw['horizons']))

    def context_risk(self, five_minute_risk: float) -> float:
        if not 0 <= five_minute_risk <= 1:
            raise ValueError("Expected a probability in [0, 1]")
        return sum(1-(1-five_minute_risk)**(t/300.) for t in self.horizons)/len(self.horizons)

    def overlap(self, dest: Destination) -> float:
        if not dest.occupied:
            return 0.
        age=dest.peer_age_seconds
        if age is None:
            return self.stationary_overlap
        if age<0 or not math.isfinite(age):
            raise ValueError("Invalid peer age")
        k=int(age)
        return self.overlap_by_age[k] if k<len(self.overlap_by_age) else self.stationary_overlap

    def choose(self, eligible: Iterable[Destination], slack_seconds: float) -> Choice | None:
        if not math.isfinite(slack_seconds):
            raise ValueError("Invalid remaining time")
        winner=None
        best=None
        for dest in eligible:
            if not 0 <= dest.exit_probability <= 1 or not 0 <= dest.service_seconds < math.inf:
                raise ValueError("Invalid duration or exit probability")
            shared=self.overlap(dest)
            foreground=self.late_per_pair_second*shared
            failure=dest.exit_probability*self.miss_if_lost
            late=dest.service_seconds>slack_seconds
            key=(late,failure+foreground,dest.occupied,dest.service_seconds,not dest.staying,dest.node)
            if best is None or key<best:
                best=key
                winner=Choice(dest.node,late,failure,foreground,shared)
        return winner

