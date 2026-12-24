"""Exact reduction of interval-valued recovery slack to a finite set of first-hit tests."""

from dataclasses import replace, dataclass
from worker import Condition, micros, initial_cost
from scheduler import require, natural


@dataclass(frozen=True)
class Slack:
    appended: int
    lower_us: int
    upper_us: int

    def __post_init__(self):
        require(
            all(natural(x) for x in (self.appended, self.lower_us, self.upper_us)), "bad interval"
        )
        require(self.lower_us <= self.upper_us, "empty interval")


def cover_interval(snapshot, request, profile, intervals):
    """Every integer slack in the closed input intervals has the same first-hit
    index as some returned condition. Weight one representative per distinct first-hit
    index per append value. This is a protection certificate, not a probability law.
    """
    intervals = tuple(intervals)
    require(bool(intervals), "empty recovery envelope")
    require(all(isinstance(x, Slack) for x in intervals), "Slack values required")
    positions = tuple(range(request.ready, request.maximum, snapshot.block)) + (request.maximum,)
    out = {}
    for it in intervals:
        # When the raw cost after a new chunk is no better, the old prefix remains usable.
        previous = None
        for k, p in enumerate(positions):
            value = (
                micros(profile.t_replay(request.context + it.appended - p, p))
                if k
                else initial_cost(request, profile, it.appended)[0]
            )
            if previous is not None and value >= previous:
                continue
            lower = max(it.lower_us, value)
            upper = it.upper_us if previous is None else min(it.upper_us, previous - 1)
            if lower <= upper:
                out[(it.appended, k)] = Condition(it.appended, lower)
            previous = value
        if it.lower_us < previous:
            out[(it.appended, len(positions))] = Condition(it.appended, it.lower_us)
    return replace(request, cases=tuple(out[k] for k in sorted(out)))


def expand_snapshot(snapshot, profile, by_session):
    require({r.key for r in snapshot.requests} == set(by_session), "coverage set mismatch")
    return replace(
        snapshot,
        requests=tuple(
            cover_interval(snapshot, r, profile, by_session[r.key]) for r in snapshot.requests
        ),
    )


def best_prefix(profile, context, completed_positions):
    """Use with actual log length and published cache boundaries at promotion time."""
    positions = tuple(completed_positions)
    require(
        bool(positions) and all(natural(p) and p <= context for p in positions),
        "bad cache position",
    )
    return min(
        ((p, micros(profile.t_replay(context - p, p))) for p in positions),
        key=lambda z: (z[1], -z[0]),
    )
