"""Runtime-independent dispatch adapter for DwellServe.

A caller supplies a fixed destination, immutable log identifiers, legal candidate
reservations, remaining work and a representative incumbent. All snapshots must come
from current controller state. No trace of subsequent events is an input.
"""

from dataclasses import dataclass
from typing import Protocol
from math import ceil, isfinite
from scheduler import Job, Resources, Result, natural, require, schedule, certify


class CostProfile(Protocol):
    def t_pre(self, n: int, p: int) -> float: ...
    def t_replay(self, n: int, p0: int = 0) -> float: ...


def micros(seconds):
    require(isfinite(seconds) and seconds >= 0, "invalid cost profile")
    return ceil(seconds * 1_000_000)


@dataclass(frozen=True)
class Condition:
    appended: int
    slack_us: int

    def __post_init__(self):
        require(natural(self.appended) and natural(self.slack_us), "invalid recovery condition")


@dataclass(frozen=True)
class Request:
    key: str
    source: str
    epoch: int
    digest: str
    context: int
    ready: int
    reserved: int
    # Longest legal candidate on this destination after the promotion check.
    maximum: int
    cases: tuple[Condition, ...]
    # Earlier verified boundaries of this same published prefix survive replanning.
    retained: tuple[int, ...] = ()

    def __post_init__(self):
        require(
            all(isinstance(s, str) and s for s in (self.key, self.source, self.digest)),
            "missing identity",
        )
        require(
            all(
                natural(k)
                for k in (self.context, self.epoch, self.ready, self.reserved, self.maximum)
            ),
            "invalid request",
        )
        require(
            self.ready < self.maximum <= self.context and self.ready <= self.reserved,
            "invalid prefix span",
        )
        require(
            type(self.cases) is tuple
            and bool(self.cases)
            and all(isinstance(c, Condition) for c in self.cases),
            "missing cases",
        )
        require(
            type(self.retained) is tuple
            and all(natural(p) and p < self.ready for p in self.retained)
            and tuple(sorted(set(self.retained))) == self.retained,
            "invalid prior boundaries",
        )
        require(len(self.cases) == len(set(self.cases)), "duplicate conditions bias coverage")


@dataclass(frozen=True)
class Snapshot:
    destination: str
    revision: int
    requests: tuple[Request, ...]
    free: Resources
    block: int = 256
    padding: int = 512
    surcharge_ppm: int = 150000

    def __post_init__(self):
        require(
            isinstance(self.destination, str) and self.destination and natural(self.revision),
            "bad worker",
        )
        require(
            type(self.requests) is tuple and all(isinstance(r, Request) for r in self.requests),
            "immutable requests required",
        )
        require(isinstance(self.free, Resources), "missing resource vector")
        require(len({r.key for r in self.requests}) == len(self.requests), "duplicate session")
        require(all(r.source != self.destination for r in self.requests), "primary is not a backup")
        require(
            natural(self.block)
            and self.block > 0
            and natural(self.padding)
            and natural(self.surcharge_ppm),
            "bad units",
        )
        require(
            all(r.reserved == 0 or r.reserved >= r.ready + self.padding for r in self.requests),
            "invalid existing reservation",
        )


@dataclass(frozen=True)
class Chain:
    job: Job
    positions: tuple[int, ...]
    residual_us: tuple[tuple[int, ...], ...]
    initial_crop: tuple[int, ...]


def initial_cost(request, profile, appended):
    return min(
        (micros(profile.t_replay(request.context + appended - p, p)), -p)
        for p in request.retained + (request.ready,)
    )


def compile_chain(snap, r, profile):
    # A tail may contain a final short chunk. A raw profile need not be monotone.
    positions = tuple(range(r.ready, r.maximum, snap.block)) + (r.maximum,)
    work = []
    mem = []
    old = r.reserved
    for a, b in zip(positions, positions[1:]):
        charge = micros(profile.t_pre(b - a, a) * (1 + snap.surcharge_ppm / 1_000_000))
        require(charge > 0, "zero-length service")
        work.append(charge)
        new = max(old, b + snap.padding)
        mem.append(new - old)
        old = new
    times = []
    cached = {}
    crops = []
    needs = []
    for case in r.cases:
        if case.appended not in cached:
            delay, neg = initial_cost(r, profile, case.appended)
            cached[case.appended] = (
                (delay,)
                + tuple(
                    micros(profile.t_replay(r.context + case.appended - p, p))
                    for p in positions[1:]
                ),
                -neg,
            )
        costs, cut = cached[case.appended]
        crops.append(cut)
        times.append(costs)
        needs.append(next((k for k, v in enumerate(costs) if v <= case.slack_us), len(positions)))
    return Chain(
        Job(r.key, tuple(work), tuple(mem), not r.reserved, tuple(needs)),
        positions,
        tuple(times),
        tuple(crops),
    )


def short_reference(snap, chains):
    """Explicit local control. Shortest committed context first, accepting whole legal targets.
    To compare with a live controller use its actual plan, not this synthetic incumbent.
    """
    require(len(chains) == len(snap.requests), "chain count")
    free = snap.free
    out = []
    for i in sorted(range(len(chains)), key=lambda i: (snap.requests[i].context, i)):
        j = chains[i].job
        cost = Resources(sum(j.work), sum(j.memory), int(j.new))
        if cost.fits(free):
            free = free.slack(cost)
            out.extend([i] * len(j.work))
    return tuple(out)


@dataclass(frozen=True)
class Ticket:
    snapshot: Snapshot
    chains: tuple[Chain, ...]
    reference: tuple[int, ...]
    result: Result

    def audit(self, profile):
        rebuilt = tuple(compile_chain(self.snapshot, r, profile) for r in self.snapshot.requests)
        require(self.chains == rebuilt, "profile or chain changed")
        pair = certify(
            tuple(c.job for c in self.chains), self.reference, self.result.plan, self.snapshot.free
        )
        require(pair == (self.result.incumbent, self.result.chosen), "trace mismatch")

    def reservations(self):
        targets = {}
        for r, c, k in zip(self.snapshot.requests, self.chains, self.result.chosen.lengths):
            if k:
                targets[r.key] = max(r.reserved, c.positions[k] + self.snapshot.padding)
        return targets


def prepare(snap, profile, reference=None, **limits):
    chains = tuple(compile_chain(snap, r, profile) for r in snap.requests)
    incumbent = short_reference(snap, chains) if reference is None else tuple(reference)
    solution = schedule([c.job for c in chains], incumbent, snap.free, **limits)
    return Ticket(snap, chains, incumbent, solution)


@dataclass(frozen=True)
class Chunk:
    revision: int
    number: int
    key: str
    epoch: int
    digest: str
    start: int
    stop: int


class Cursor:
    """Call under the worker's scheduler lock AFTER an atomic reservation.
    External changes to log, ownership, assigned worker, credit bucket, allocation or
    allowed background service invalidate the revision. Foreground pauses simply wait.
    """

    def __init__(self, ticket, profile, current):
        require(ticket.snapshot == current, "stale plan at admission")
        ticket.audit(profile)
        self.ticket = ticket
        self.index = 0
        self.inflight = None
        self.done = [0] * len(ticket.chains)
        self.valid = True

    def check(self, revision):
        if revision != self.ticket.snapshot.revision:
            self.valid = False
        require(self.valid, "stale plan: rebuild from the latest published prefix")

    def issue(self, revision, foreground=False):
        self.check(revision)
        if self.inflight is not None or foreground or self.index == len(self.ticket.result.plan):
            return None
        i = self.ticket.result.plan[self.index]
        r = self.ticket.snapshot.requests[i]
        p = self.ticket.chains[i].positions
        k = self.done[i]
        self.inflight = Chunk(revision, self.index, r.key, r.epoch, r.digest, p[k], p[k + 1])
        return self.inflight

    def complete(self, revision, chunk):
        self.check(revision)
        require(
            self.inflight is not None and chunk == self.inflight, "late or conflicting completion"
        )
        i = self.ticket.result.plan[self.index]
        self.done[i] += 1
        self.index += 1
        self.inflight = None

    def recover(self, revision, i, condition):
        """Return the best usable cached length. Crop the surviving cache to this point.
        A zero-length unbuilt option is a cold recovery, not a reservation.
        """
        self.check(revision)
        require(natural(i) and i < len(self.done), "unknown job")
        chain = self.ticket.chains[i]
        require(natural(condition) and condition < len(chain.residual_us), "undeclared condition")
        costs = chain.residual_us[condition]
        k = min(range(self.done[i] + 1), key=lambda j: (costs[j], -j))
        return (chain.positions[k] if k else chain.initial_crop[condition]), costs[k]
