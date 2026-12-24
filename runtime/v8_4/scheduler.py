"""Exact local replanning of a frozen standby queue. No clock, datasets or model required.
All charged service is expressed in nonnegative integer units. A plan is the sequence of
job indices whose next chunk is executed. Local deadlines are derived from the incumbent.
"""

from dataclasses import dataclass
from typing import Optional
from math import prod


def require(condition, message):
    if not condition:
        raise ValueError(message)


def natural(x):
    return type(x) is int and x >= 0


@dataclass(frozen=True)
class Resources:
    work: int
    memory: int
    credits: int

    def __post_init__(self):
        require(
            all(natural(x) for x in (self.work, self.memory, self.credits)),
            "invalid capacity or cost",
        )

    def fits(self, other):
        return (
            self.work <= other.work
            and self.memory <= other.memory
            and self.credits <= other.credits
        )

    def add(self, other):
        return Resources(
            self.work + other.work, self.memory + other.memory, self.credits + other.credits
        )

    def slack(self, other):
        return Resources(
            self.work - other.work, self.memory - other.memory, self.credits - other.credits
        )


ZERO = Resources(0, 0, 0)


@dataclass(frozen=True)
class Job:
    key: str
    # Per-chunk marginal work and reservation increments. New copies take one credit, once.
    work: tuple[int, ...]
    memory: tuple[int, ...]
    new: bool
    # First usable stage for each condition. 0 = protected initially, len(work)+1 = infeasible.
    need: tuple[int, ...]

    def __post_init__(self):
        require(type(self.key) is str and bool(self.key), "invalid key")
        require(
            all(type(x) is tuple for x in (self.work, self.memory, self.need)),
            "immutable tuples required",
        )
        require(len(self.work) == len(self.memory) > 0 and type(self.new) is bool, "invalid chain")
        require(all(natural(x) and x > 0 for x in self.work), "nonpositive work")
        require(all(natural(x) for x in self.memory), "negative memory")
        require(
            bool(self.need) and all(natural(x) and x <= len(self.work) + 1 for x in self.need),
            "bad condition",
        )

    def step(self, k):
        return Resources(self.work[k], self.memory[k], int(self.new and k == 0))


@dataclass(frozen=True)
class Trace:
    used: Resources
    lengths: tuple[int, ...]
    first: tuple[tuple[Optional[int], ...], ...]
    area: int


@dataclass(frozen=True)
class Result:
    plan: tuple[int, ...]
    incumbent: Trace
    chosen: Trace
    exact: bool
    states: int
    reason: str


def trace(jobs, plan, limit, horizon=None):
    require(len(set(j.key for j in jobs)) == len(jobs), "duplicate session")
    length = [0] * len(jobs)
    arrivals = [[0] for _ in jobs]
    used = ZERO
    for i in plan:
        require(natural(i) and i < len(jobs), "unknown job")
        k = length[i]
        require(k < len(jobs[i].work), "past end of chain")
        used = used.add(jobs[i].step(k))
        require(used.fits(limit), "insufficient resources")
        length[i] += 1
        arrivals[i].append(used.work)
    first = tuple(
        tuple(times[k] if k < len(times) else None for k in j.need)
        for j, times in zip(jobs, arrivals)
    )
    horizon = limit.work if horizon is None else horizon
    require(natural(horizon) and used.work <= horizon, "invalid horizon")
    area = sum(horizon + 1 - t for row in first for t in row if t is not None)
    return Trace(used, tuple(length), first, area)


def certify(jobs, incumbent, plan, capacity):
    """Independent replay of both schedules, including every intermediate resource prefix."""
    ref = trace(jobs, incumbent, capacity)
    ref = trace(jobs, incumbent, ref.used)
    alt = trace(jobs, plan, ref.used)
    for i, (old, new) in enumerate(zip(ref.first, alt.first)):
        for c, (deadline, completion) in enumerate(zip(old, new)):
            if deadline is not None:
                require(
                    completion is not None and completion <= deadline,
                    f"coverage regressed: {jobs[i].key}, condition {c}",
                )
    require(alt.area >= ref.area, "area regression")
    return ref, alt


def trim(jobs, reference, ref):
    """Safe fallback. Keep every chunk up to the last reached milestone of each chain."""
    left = [max((k for k in j.need if k <= end), default=0) for j, end in zip(jobs, ref.lengths)]
    out = []
    for i in reference:
        if left[i]:
            out.append(i)
            left[i] -= 1
    return tuple(out)


def locked_prefix(jobs, reference):
    """Positive work and a tight first-hit deadline force an entire uninterrupted segment.
    Stop at the first switch away from a chain with uncredited work.
    """
    reached = [0] * len(jobs)
    thresholds = [set(j.need) for j in jobs]
    cut = 0
    for p, i in enumerate(reference):
        if p > cut and reference[p - 1] != i:
            break
        reached[i] += 1
        if reached[i] in thresholds[i]:
            cut = p + 1
    return tuple(reference[:cut])


def quality(t):
    return (t.area, -t.used.work, -t.used.memory, -t.used.credits)


def schedule(jobs, reference, capacity, *, max_states=50000, max_edges=300000, targets=None):
    """Find the best discrete coverage area, then minimize work, memory and starts.
    Size limits select a certified fallback, never an uncertified approximate answer.
    Pass None for either limit to disable it. Reference job selection is external.
    The optional targets vector fixes all terminal lengths. When a size guard trips
    the fallback is certified against the reference but may not match the targets.
    Callers requesting fixed lengths must check exact before using a proposal.
    """
    jobs, reference = tuple(jobs), tuple(reference)
    for b in (max_states, max_edges):
        require(b is None or natural(b), "invalid solver bound")
    ref = trace(jobs, reference, capacity)
    budget = ref.used
    base = trim(jobs, reference, ref)

    def finish(plan, exact, seen, reason):
        before, after = certify(jobs, reference, plan, capacity)
        return Result(tuple(plan), before, after, exact, seen, reason)

    if targets is not None:
        targets = tuple(targets)
        require(len(jobs) == len(targets), "target dimensions")
        cost = ZERO
        for j, k, end in zip(jobs, targets, ref.lengths):
            m = max((q for q in j.need if q <= end), default=0)
            require(natural(k) and m <= k <= len(j.work), "target violates a deadline or chain")
            for v in range(k):
                cost = cost.add(j.step(v))
        require(cost.fits(budget), "target exceeds the reference")
    # Only useful stages can be terminal. Each edge ends at a newly reached threshold.
    # Non-milestone work interleaved before a milestone can be postponed to immediately
    # before it without delaying any earlier milestone of any other chain.
    locked = locked_prefix(jobs, reference)
    initial = trace(jobs, locked, budget)
    chains = []
    for i, j in enumerate(jobs):
        if j.new and not budget.credits:
            continue
        cost = ZERO
        prev = initial.lengths[i]
        prior = ZERO
        edges = []
        counts = {}
        for k in j.need:
            counts[k] = counts.get(k, 0) + 1
        top = len(j.work) if targets is None else targets[i]
        if targets is not None:
            counts.setdefault(top, 0)  # mandatory tail, no artificial reward
        for k in range(1, top + 1):
            cost = cost.add(j.step(k - 1))
            if not cost.fits(budget):
                break
            if k <= prev:
                prior = cost
                continue
            if k in counts:
                delta = cost.slack(edges[-1][-1] if edges else prior)
                deadline = ref.first[i][j.need.index(k)] if counts[k] else None
                edges.append((k - prev, delta, deadline, counts[k], cost))
                prev = k
        if edges:
            chains.append((i, tuple(edges)))
    n = len(chains)
    bound = prod(1 + len(edges) for _, edges in chains)
    if (max_states is not None and bound > max_states) or (
        max_edges is not None and n * bound > max_edges
    ):
        return finish(base, False, 0, "state limit: certified reference truncation")
    # Breadth by number of reached milestones gives a topological traversal.
    start = (0,) * n
    init = initial.area
    best_key = (init, 0, 0, 0)
    answer = None
    values = {start: (init, initial.used)}
    pred = {}
    layer = [start]
    while layer:
        future = []
        for state in layer:
            area, used = values[state]
            terminal = True
            for a, (_, edges) in enumerate(chains):
                k = state[a]
                # If a later deadline is mandatory, so is the next one on the same chain.
                if k < len(edges) and (targets is not None or edges[k][2] is not None):
                    terminal = False
                    break
            if terminal:
                key = (area, -used.work, -used.memory, -used.credits)
                if answer is None or key > best_key:
                    answer, best_key = state, key
            for a, (i, edges) in enumerate(chains):
                k = state[a]
                if k == len(edges):
                    continue
                count, delta, deadline, gain, _ = edges[k]
                nxt = used.add(delta)
                if not nxt.fits(budget):
                    continue
                if deadline is not None and nxt.work > deadline:
                    continue
                next_state = state[:a] + (k + 1,) + state[a + 1 :]
                score = area + gain * (budget.work + 1 - nxt.work)
                previous = values.get(next_state)
                if previous is not None and previous[0] >= score:
                    continue
                if previous is None:
                    future.append(next_state)
                values[next_state] = (score, nxt)
                pred[next_state] = (state, i, count)
        layer = future
    require(answer is not None, "reference feasibility invariant failed")
    plan = []
    while answer != start:
        answer, i, count = pred[answer]
        plan.extend([i] * count)
    result = finish(
        locked + tuple(reversed(plan)),
        True,
        len(values),
        (
            "optimal on the frozen candidate set"
            if targets is None
            else "optimal order at fixed allocation"
        ),
    )
    if targets is not None:
        require(result.chosen.lengths == targets, "target reconstruction")
    require(quality(result.chosen) == best_key, "reconstructed plan differs from optimum")
    return result
