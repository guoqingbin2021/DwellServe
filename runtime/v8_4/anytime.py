"""V8 controller. Two resource contracts, a common deadline witness, and a bounded search.
An action ends only at useful thresholds. All bounds are deterministic integer inequalities.
"""

from dataclasses import dataclass
from collections import Counter
from heapq import heappop, heappush
from random import Random
from time import monotonic_ns
from worker import Ticket, compile_chain, short_reference
from hybrid import Decision, ErrorBound, Limits, mandatory, costs, decide
from scheduler import Result, Resources, ZERO, trace, trim, locked_prefix, natural, require
from learning import features, local, shared, LOCAL, Critic


@dataclass(frozen=True)
class Search:
    states: int = 4096
    edges: int = 30000
    wall_us: int | None = None

    def __post_init__(self):
        require(
            natural(self.states)
            and natural(self.edges)
            and (self.wall_us is None or natural(self.wall_us)),
            "invalid limit",
        )


def check(jobs, old, plan, free, mode):
    """Replay independent of the search. Only 'strict' inherits the spending bound of R."""
    require(mode in ("strict", "pool"), "unknown budget semantics")
    ref = trace(jobs, old, free)
    cap = ref.used if mode == "strict" else free
    horizon = min(cap.work, sum(sum(j.work) for j in jobs))
    ref = trace(jobs, old, cap, horizon)
    got = trace(jobs, plan, cap, horizon)
    for a, b in zip(ref.first, got.first, strict=True):
        for x, y in zip(a, b, strict=True):
            require(x is None or y is not None and y <= x, "late baseline threshold")
    require(got.area >= ref.area, "lost coverage")
    return ref, got


@dataclass(frozen=True)
class V8Ticket(Ticket):
    mode: str

    def audit(self, profile):
        ch = tuple(compile_chain(self.snapshot, r, profile) for r in self.snapshot.requests)
        require(
            ch == self.chains and self.reference == short_reference(self.snapshot, ch),
            "altered short reference",
        )
        ref, got = check(
            tuple(c.job for c in ch),
            self.reference,
            self.result.plan,
            self.snapshot.free,
            self.mode,
        )
        require((ref, got) == (self.result.incumbent, self.result.chosen), "trace mismatch")


@dataclass(frozen=True)
class Proof:
    metric: str
    lower: int
    upper: int
    expanded: int
    edges: int
    stopped: str

    @property
    def gap(self):
        return self.upper - self.lower


@dataclass(frozen=True)
class Pick(Decision):
    bound: Proof | None = None


def plus(a, b):
    return a[0] + b[0], a[1] + b[1]


def run(
    snap,
    profile,
    *,
    mode="pool",
    obs=None,
    model=None,
    search=Search(),
    limits=Limits(),
    margin=ErrorBound(),
    explore=None,
    clock=monotonic_ns,
    baseline=None,
    carry=None,
    folds=()
):
    """For pure DP maximize area. For policy improvement minimize predicted disruptions
    with a hard predicted-service constraint. Proof.gap is on the primary objective.
    Optional elapsed bound applies only to the expansion loop, not verification or V6.
    """
    if baseline is None:
        anchor = decide(snap, profile, limits=limits).ticket
    else:
        anchor = baseline
        require(anchor.snapshot == snap, "stale anchor")
        anchor.audit(profile)
    chains = anchor.chains
    jobs = tuple(c.job for c in chains)
    old = short_reference(snap, chains)
    require(old == anchor.reference, "wrong comparator")
    start_plan = anchor.result.plan
    ref, inc = check(jobs, old, start_plan, snap.free, mode)
    cap = ref.used if mode == "strict" else snap.free
    W = min(cap.work, sum(sum(j.work) for j in jobs))
    if carry is not None:
        require(mode == "pool" and isinstance(carry, Resources), "wrong accounting mode")
        total = ref.used.add(carry)
        cap = Resources(
            min(cap.work, total.work),
            min(cap.memory, total.memory),
            min(cap.credits, total.credits),
        )
    require(
        not folds
        or model is not None
        and all(
            isinstance(q, Critic)
            and q.steps
            and q.target == model.target
            and q.half_life_us is None
            for q in folds
        ),
        "mismatched stability models",
    )
    minima = mandatory(jobs, ref)
    table = costs(jobs)
    # A threshold also partitions an interval of equivalent recovery allowances.
    hits = tuple(Counter(j.need) for j in jobs)
    choices = tuple(
        tuple(sorted({0} | {k for k in h if 0 < k < len(t) and t[k].fits(cap)}))
        for h, t in zip(hits, table)
    )
    deadlines = tuple(
        {q: d for q, d in zip(j.need, ts) if d is not None} for j, ts in zip(jobs, ref.first)
    )
    base = trim(jobs, old, ref)

    def make(seq, status, bound=None, expected=None):
        a, b = check(jobs, old, seq, snap.free, mode)
        require(b.used.fits(cap), "budget replay failure")
        exact = bound is not None and bound.stopped == "complete"
        z = Result(tuple(seq), a, b, exact, bound.expanded if bound else 0, status)
        tic = V8Ticket(snap, chains, old, z, mode)
        tic.audit(profile)
        if expected is not None:
            # Recompute values by the full feature pipeline, independent of the bounds.
            v0 = model.costs(features(anchor, obs))
            v1 = model.costs(features(tic, obs))
            require(expected == (v0, v1), "prediction reconciliation failed")
            require(tuple(seq) == start_plan or margin.allows(v1, v0), "model constraint")
            if tuple(seq) != start_plan:
                for q in folds:
                    old_score = q.costs(features(anchor, obs))
                    new_score = q.costs(features(tic, obs))
                    require(
                        margin.allows(new_score, old_score) and new_score[0] < old_score[0],
                        "unstable action",
                    )
        return Pick(
            tic,
            anchor,
            status,
            bound.edges if bound else 0,
            None if expected is None else expected[0],
            None if expected is None else expected[1],
            bound,
        )

    if explore is not None:
        require(natural(explore), "training seed")
        rng = Random(explore)
        # Preserve the mandatory suffix at every draw. Sampling is for data collection only.
        seq = list(base)
        cost = trace(jobs, seq, cap).used
        order = list(range(len(jobs)))
        rng.shuffle(order)
        for i in order:
            m = minima[i]
            legal = [
                k
                for k in choices[i]
                if k >= m and cost.add(table[i][k].slack(table[i][m])).fits(cap)
            ]
            k = rng.choice(legal)
            cost = cost.add(table[i][k].slack(table[i][m]))
            seq.extend([i] * (k - m))
        return make(seq, "exploration")
    learn = model is not None
    if learn:
        require(
            isinstance(model, Critic) and model.steps > 0 and model.half_life_us is None,
            "invalid evaluation target",
        )
        obs.bind(snap)
        anchor_value = model.costs(features(anchor, obs))
        adjusted = (anchor_value[0] - 2 * margin.disruptions, anchor_value[1] - 2 * margin.service)
        parts = [
            {k: model.costs(local(snap, chains, obs, i, k)) for k in row}
            for i, row in enumerate(choices)
        ]

        def predict(ks, usage):
            scores = [p[k] for p, k in zip(parts, ks)]
            return plus(
                (sum(z[0] for z in scores), sum(z[1] for z in scores)),
                model.costs(shared(snap, obs, usage), len(LOCAL)),
            )

        require(predict(inc.lengths, inc.used) == anchor_value, "value mismatch")

        checks = [(q, q.costs(features(anchor, obs))) for q in folds]

        def stable(ks, used):
            if not checks:
                return True
            parts = [local(snap, chains, obs, i, k) for i, k in enumerate(ks)]
            x = tuple(sum(p[j] for p in parts) for j in range(len(LOCAL))) + shared(snap, obs, used)
            for q, old_score in checks:
                new_score = q.costs(x)
                if new_score[0] >= old_score[0] or not margin.allows(new_score, old_score):
                    return False
            return True

    # For any completion, minimum used resources include all remaining obligations.
    # For any branch, independent chains can finish no earlier than if served alone.
    def bounds(ks, used, area):
        minimum = ZERO
        for i, k in enumerate(ks):
            minimum = minimum.add(table[i][max(k, minima[i])])
        if not minimum.fits(cap):
            return None
        ub = area
        options = []
        for i, k in enumerate(ks):
            bottom = max(k, minima[i])
            available = []
            for v in choices[i]:
                if v < k:
                    continue
                if v >= bottom:
                    if not minimum.add(table[i][v].slack(table[i][bottom])).fits(cap):
                        break
                    if learn:
                        available.append(parts[i][v])
                if v == k:
                    continue
                earliest = used.work + table[i][v].work - table[i][k].work
                if earliest > deadlines[i].get(v, W):
                    return None
                ub += hits[i][v] * (W + 1 - earliest)
            if learn:
                options.append(available)
        if not learn:
            return (-ub,)
        # Every shared feature is monotone in per-resource headroom. A sign-aware
        # box gives a common lower bound, including negative linear coefficients.
        lo = shared(snap, obs, cap)
        hi = shared(snap, obs, minimum)
        common = []
        for weights in (model.disruptions, model.service):
            common.append(
                sum(
                    min(w * l, w * h) for w, l, h in zip(weights[len(LOCAL) :], lo, hi, strict=True)
                )
            )

        def relaxation(mu):
            return (
                common[0]
                + mu * (common[1] - adjusted[1])
                + sum(min(d + mu * h for d, h in group) for group in options)
            )

        low_h = common[1] + sum(min(h for d, h in group) for group in options)
        low_d = relaxation(0)
        if low_h > adjusted[1] or low_d > adjusted[0]:
            return None
        # All nonnegative dual prices give valid lower bounds; rational dyadic
        # probes cannot change the objective or remove a feasible optimum.
        for denom in (1, 16, 256, 4096, 65536):
            z = (
                denom * common[0]
                + common[1]
                - adjusted[1]
                + sum(min(denom * d + h for d, h in group) for group in options)
            )
            low_d = max(low_d, -((-z) // denom))
        if low_d > adjusted[0]:
            return None
        return low_d, low_h, -ub

    locked = locked_prefix(jobs, old)
    start = trace(jobs, locked, cap, W)
    best_plan = start_plan
    best_score = anchor_value if learn else None
    best = (anchor_value + (-inc.area,) if learn else (-inc.area,)) + (
        inc.used.work,
        inc.used.memory,
        inc.used.credits,
        start_plan,
    )
    queue = []
    seen = {}
    serial = 0

    def submit(path, ks, used, area):
        nonlocal best, best_score, best_plan, serial
        prior = seen.get(ks)
        if prior is not None and prior >= area:
            return
        seen[ks] = area
        if all(k >= m for k, m in zip(ks, minima)):
            score = predict(ks, used) if learn else None
            if not learn or (margin.allows(score, anchor_value) and stable(ks, used)):
                key = (score or ()) + (-area, used.work, used.memory, used.credits, path)
                if key < best:
                    best, best_score, best_plan = key, score, path
        lower = bounds(ks, used, area)
        if lower is not None and lower <= best[: len(lower)]:
            serial += 1
            heappush(queue, (lower, serial, ks, path, used, area))

    submit(locked, start.lengths, start.used, start.area)
    expanded = edges = 0
    stop = "complete"
    stop_ns = None if search.wall_us is None else clock() + 1000 * search.wall_us
    while queue:
        lb, seq, ks, path, used, area = queue[0]
        if seen[ks] > area or lb > best[: len(lb)]:
            heappop(queue)
            continue
        if expanded >= search.states:
            stop = "states"
            break
        if stop_ns is not None and clock() >= stop_ns:
            stop = "time"
            break
        # Keep the parent's bound alive if interrupted partway through its children.
        heappop(queue)
        expanded += 1
        for i, k in enumerate(ks):
            top = next((v for v in choices[i] if v > k), None)
            if top is None:
                continue
            if edges >= search.edges or (stop_ns is not None and clock() >= stop_ns):
                stop = "edges" if edges >= search.edges else "time"
                heappush(queue, (lb, seq, ks, path, used, area))
                break
            edges += 1
            u = used.add(table[i][top].slack(table[i][k]))
            if not u.fits(cap) or u.work > deadlines[i].get(top, W):
                continue
            new = ks[:i] + (top,) + ks[i + 1 :]
            submit(path + (i,) * (top - k), new, u, area + hits[i][top] * (W + 1 - u.work))
        if stop != "complete":
            break
    lower = min(best[0], queue[0][0][0]) if queue else best[0]
    proof = (
        Proof("predicted_D_x1e12", lower, best[0], expanded, edges, stop)
        if learn
        else Proof("area", -best[0], -lower, expanded, edges, stop)
    )
    status = ("learned" if best_plan != start_plan else "retained") if learn else "coverage-" + mode
    return make(best_plan, status, proof, (anchor_value, best_score) if learn else None)
