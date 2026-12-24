"""Certified semi-Markov controller. A learned value can rank allocations, never set limits.
Call decide BEFORE booking, with a fixed set of legal candidates on one destination.
"""

from dataclasses import dataclass, replace
from random import Random
from scheduler import (
    ZERO,
    Result,
    require,
    natural,
    trace,
    schedule,
    certify,
    locked_prefix,
)
from worker import Ticket, compile_chain, short_reference
from learning import Critic, Observed, features, local, shared, LOCAL


class Exhausted(Exception):
    pass


@dataclass(frozen=True)
class Limits:
    states: int = 50000
    edges: int = 300000
    allocations: int = 100000  # label expansions, not elapsed time

    def __post_init__(self):
        require(
            all(natural(x) for x in (self.states, self.edges, self.allocations)), "bad search bound"
        )


@dataclass(frozen=True)
class ErrorBound:
    # Absolute per-action errors, rounded UP in fixed-point score units (S*Q).
    # Zeros without an actual error certificate are a prediction-only gate.
    disruptions: int = 0
    service: int = 0

    def __post_init__(self):
        require(natural(self.disruptions) and natural(self.service), "invalid bound")

    def allows(self, a, b):
        guarded = (a[0] + 2 * self.disruptions, a[1] + 2 * self.service)
        return weak(guarded, b) and guarded != b


@dataclass(frozen=True)
class Decision:
    ticket: Ticket
    anchor: Ticket
    status: str
    expanded: int = 0
    predicted_anchor: tuple[int, int] | None = None
    predicted_selected: tuple[int, int] | None = None

    @property
    def reserve(self):
        return self.ticket.snapshot.free.slack(self.ticket.result.chosen.used)


def add(x, y):
    return x[0] + y[0], x[1] + y[1]


def weak(x, y):
    return x[0] <= y[0] and x[1] <= y[1]


def mandatory(jobs, ref):
    """Floor of the allocation box, derived entirely from the incumbent."""
    return tuple(
        max((q for q in j.need if q <= k), default=0)
        for j, k in zip(jobs, ref.lengths, strict=True)
    )


def costs(jobs):
    table = []
    for j in jobs:
        row = [ZERO]
        for k in range(len(j.work)):
            row.append(row[-1].add(j.step(k)))
        table.append(tuple(row))
    return tuple(table)


def suffix_minimum(table, floor):
    suffix = [ZERO]
    for row, k in reversed(tuple(zip(table, floor, strict=True))):
        suffix.append(row[k].add(suffix[-1]))
    return suffix[::-1]


def verify(anchor, candidate, profile):
    """Recompile both traces from authoritative data, even for a learned proposal."""
    require(
        isinstance(candidate, Ticket)
        and candidate.snapshot == anchor.snapshot
        and candidate.reference == anchor.reference
        and candidate.chains == anchor.chains,
        "proposal altered the reference, identity or constraints",
    )
    candidate.audit(profile)
    return candidate


def prune(rows):
    # Equal accumulated resources imply identical extension sets and identical shared
    # cost for any fixed continuation. Keep the two-dimensional lower Pareto boundary.
    best = None
    for score, path in sorted(rows):
        if best is None or score[1] < best:
            yield score, path
            best = score[1]


def allocate(anchor, obs, critic, limit, explore_seed=None, error=ErrorBound()):
    """Exact signed-integer allocation search. Exploration is explicit, training only.
    Return an allocation, predicted cost pairs, and number of inspected labels.
    """
    snap = anchor.snapshot
    chains = anchor.chains
    jobs = tuple(c.job for c in chains)
    ref = anchor.result.incumbent
    budget = ref.used
    floor = mandatory(jobs, ref)
    table = costs(jobs)
    suffix = suffix_minimum(table, floor)
    before = critic.costs(features(anchor, obs))
    inspected = 0
    if explore_seed is not None:
        # Sequential full-support sampling. Feasibility of the remaining minimum
        # allocation is checked at every draw. No uniformity over vectors is assumed.
        require(natural(explore_seed), "bad training seed")
        rng = Random(explore_seed)
        picked = ()
        used = ZERO
        total = (0, 0)
        for i, row in enumerate(table):
            legal = []
            for k in range(floor[i], len(row)):
                inspected += 1
                if inspected > limit:
                    raise Exhausted
                if not used.add(row[k]).add(suffix[i + 1]).fits(budget):
                    break
                legal.append(k)
            k = rng.choice(legal)
            picked += (k,)
            used = used.add(row[k])
            total = add(total, critic.costs(local(snap, chains, obs, i, k)))
        return (
            picked,
            before,
            add(total, critic.costs(shared(snap, obs, used), len(LOCAL))),
            inspected,
        )
    labels = {ZERO: [((0, 0), ())]}
    for i, row in enumerate(table):
        new = {}
        partial = {}
        for used, group in labels.items():
            for k in range(floor[i], len(row)):
                nxt = used.add(row[k])
                if not nxt.add(suffix[i + 1]).fits(budget):
                    break
                if k not in partial:
                    partial[k] = critic.costs(local(snap, chains, obs, i, k))
                dest = new.setdefault(nxt, [])
                for score, path in group:
                    inspected += 1
                    if inspected > limit:
                        raise Exhausted
                    dest.append((add(score, partial[k]), path + (k,)))
        labels = {u: list(prune(rows)) for u, rows in new.items()}
    best = None
    for used, group in labels.items():
        common = critic.costs(shared(snap, obs, used), len(LOCAL))
        for score, path in group:
            value = add(score, common)
            if error.allows(value, before):
                key = (value, used.work, used.memory, used.credits, path)
                if best is None or key < best:
                    best = key
    if best is None:
        return anchor.result.chosen.lengths, before, before, inspected
    return best[-1], before, best[0], inspected


def decide(
    snapshot,
    profile,
    obs=None,
    critic=None,
    reference=None,
    *,
    limits=Limits(),
    explore_seed=None,
    error=ErrorBound()
):
    """Invalid baseline inputs stop admission. A failed learning layer returns audited V6.
    Exploration must be requested with an explicit nonnegative seed for training.
    """
    chains = tuple(compile_chain(snapshot, r, profile) for r in snapshot.requests)
    jobs = tuple(c.job for c in chains)
    old = short_reference(snapshot, chains) if reference is None else tuple(reference)
    trace(jobs, old, snapshot.free)  # validate the incumbent before extracting its locked prefix
    if locked_prefix(jobs, old) == old:
        pair = certify(jobs, old, old, snapshot.free)
        t = Ticket(
            snapshot, chains, old, Result(old, *pair, True, 0, "incumbent uniquely feasible")
        )
        t.audit(profile)
        return Decision(t, t, "forced")
    kw = dict(max_states=limits.states, max_edges=limits.edges)
    base = schedule(jobs, old, snapshot.free, **kw)
    anchor = Ticket(snapshot, chains, old, base)
    anchor.audit(profile)
    if not base.exact:
        return Decision(anchor, anchor, "v6-size-fallback")
    if critic is None:
        return Decision(anchor, anchor, "v6-only")
    if mandatory(jobs, base.incumbent) == base.incumbent.lengths:
        return Decision(anchor, anchor, "allocation-fixed")
    try:
        require(isinstance(critic, Critic) and isinstance(obs, Observed), "invalid value layer")
        obs.bind(snapshot)
        if critic.steps == 0 and explore_seed is None:
            return Decision(anchor, anchor, "cold")
        require(type(error) is ErrorBound, "invalid error bound")
        k, b, a, n = allocate(anchor, obs, critic, limits.allocations, explore_seed, error)
        require(critic.costs(features(anchor, obs)) == b, "inconsistent anchor value")
        if k == base.chosen.lengths:
            require(a == b, "inconsistent equal allocation scores")
            return Decision(anchor, anchor, "retained", n, b, b)
        result = schedule(jobs, old, snapshot.free, targets=k, **kw)
        if not result.exact:
            return Decision(anchor, anchor, "order-size-fallback", n, b, b)
        proposal = verify(anchor, replace(anchor, result=result), profile)
        require(
            result.chosen.lengths == k and a == critic.costs(features(proposal, obs)),
            "inconsistent value or allocation",
        )
        if explore_seed is None:
            require(error.allows(a, b), "predicted cost guard")
        return Decision(
            proposal, anchor, "exploration" if explore_seed is not None else "learned", n, b, a
        )
    except Exhausted:
        return Decision(anchor, anchor, "allocation-size-fallback")
    except (ArithmeticError, ValueError, IndexError, TypeError, KeyError, AttributeError):
        # Fail closed. Do not commit if even the reference no longer passes the audit.
        anchor.audit(profile)
        return Decision(anchor, anchor, "invalid-proposal")
