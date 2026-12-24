"""Two cost critics for event-time policy iteration. Pure Python; no log reader at dispatch.
An action is a final vector of prefix allocations, executed by the deterministic order DP.
"""

from dataclasses import dataclass, asdict
from math import isfinite, fsum, exp2
from pathlib import Path
import json
from scheduler import require, natural

S = 10_000  # fixed-point feature unit
Q = 100_000_000  # coefficient unit
LOCAL = (
    "prefix",
    "source_risk_prefix",
    "dest_risk_prefix",
    "uncovered_risk",
    "new_copy",
    "new_risk",
    "backlog_prefix",
    "active_prefix",
    "extension",
    "log_size_prefix",
    "source_dest_risk_prefix",
)
GLOBAL = (
    "bias",
    "load",
    "backlog",
    "risk",
    "destination_risk",
    "work_left",
    "memory_left",
    "credits_left",
    "work_left_load",
    "memory_left_load",
    "credits_left_load",
    "work_left_sq",
    "memory_left_sq",
    "credits_left_sq",
    "work_left_pressure",
    "memory_left_pressure",
    "credits_left_pressure",
    "work_pressure",
    "memory_pressure",
    "credit_pressure",
    "remaining_horizon",
    "remaining_bucket",
    "work_left_horizon",
    "work_left_bucket",
    "memory_left_horizon",
    "credits_left_bucket",
    "recovery_queue",
)
NAMES = LOCAL + GLOBAL
EMPTY = (0,) * len(NAMES)


def ratio(a, b):
    return S * a // b if b else 0


def cross(x, y):
    return x * y // S


@dataclass(frozen=True)
class Observed:
    # All features are causal, in basis points. Inputs must share snapshot order.
    revision: int
    source_risk: tuple[int, ...]
    active: tuple[bool, ...]
    dest_risk: int
    load: int
    backlog: int
    pressure: tuple[int, int, int]  # compute, memory, starts

    horizon: int = 0
    bucket: int = 0
    recovering: int = 0
    keys: tuple[str, ...] | None = None

    def __post_init__(self):
        require(natural(self.revision), "invalid observation revision")
        require(
            type(self.source_risk) is tuple
            and type(self.active) is tuple
            and type(self.pressure) is tuple
            and len(self.pressure) == 3,
            "invalid state",
        )
        require(all(type(v) is bool for v in self.active), "active flags")
        require(
            all(
                natural(v) and v <= S
                for v in self.source_risk
                + self.pressure
                + (
                    self.dest_risk,
                    self.load,
                    self.backlog,
                    self.horizon,
                    self.bucket,
                    self.recovering,
                )
            ),
            "bad state scale",
        )

    def bind(self, snapshot):
        require(
            self.revision == snapshot.revision
            and (self.keys is None or self.keys == tuple(r.key for r in snapshot.requests))
            and len(self.source_risk) == len(self.active) == len(snapshot.requests),
            "stale or incomplete state",
        )


def local(snap, chains, obs, i, k):
    r = snap.requests[i]
    c = chains[i]
    p = c.positions[k]
    risk = obs.source_risk[i]
    frac = ratio(p, r.context)
    unprotected = ratio(sum(h > k for h in c.job.need), len(c.job.need))
    new = S * int(k > 0 and c.job.new)
    log_scale = ratio(r.context, r.context + snap.block)
    part = (
        frac,
        cross(risk, frac),
        cross(obs.dest_risk, frac),
        cross(risk, unprotected),
        new,
        cross(new, risk),
        cross(obs.backlog, frac),
        frac * int(obs.active[i]),
        ratio(p - r.ready, r.context),
        cross(log_scale, frac),
        cross(cross(risk, obs.dest_risk), frac),
    )
    return tuple(v // len(chains) for v in part)


def shared(snap, obs, used):
    f = snap.free
    free = f.slack(used)
    left = (ratio(free.work, f.work), ratio(free.memory, f.memory), ratio(free.credits, f.credits))
    return (
        (
            S,
            obs.load,
            obs.backlog,
            sum(obs.source_risk) // max(1, len(obs.source_risk)),
            obs.dest_risk,
        )
        + left
        + tuple(cross(x, obs.load) for x in left)
        + tuple(cross(x, x) for x in left)
        + tuple(cross(x, p) for x, p in zip(left, obs.pressure))
        + obs.pressure
        + (
            obs.horizon,
            obs.bucket,
            cross(left[0], obs.horizon),
            cross(left[0], obs.bucket),
            cross(left[1], obs.horizon),
            cross(left[2], obs.bucket),
            obs.recovering,
        )
    )


def features(ticket, obs):
    obs.bind(ticket.snapshot)
    parts = [
        local(ticket.snapshot, ticket.chains, obs, i, k)
        for i, k in enumerate(ticket.result.chosen.lengths)
    ]
    return tuple(sum(p[j] for p in parts) for j in range(len(LOCAL))) + shared(
        ticket.snapshot, obs, ticket.result.chosen.used
    )


def dot(w, x):
    return sum(a * b for a, b in zip(w, x, strict=True))


@dataclass(frozen=True)
class Critic:
    disruptions: tuple[int, ...] = EMPTY
    service: tuple[int, ...] = EMPTY
    steps: int = 0
    target: str = "reference"
    half_life_us: int | None = None

    def __post_init__(self):
        require(self.target in ("reference", "immediate"), "unknown critic target")
        require(
            self.half_life_us is None or (natural(self.half_life_us) and self.half_life_us > 0),
            "bad half life",
        )
        require(natural(self.steps), "invalid iteration")
        for w in (self.disruptions, self.service):
            require(
                type(w) is tuple
                and len(w) == len(NAMES)
                and all(type(t) is int and abs(t) <= 10**17 for t in w),
                "invalid weights",
            )

    def costs(self, x, offset=0):
        require(offset >= 0 and len(x) + offset <= len(NAMES), "bad feature dimension")
        return tuple(dot(w[offset : offset + len(x)], x) for w in (self.disruptions, self.service))

    def save(self, path):
        Path(path).write_text(
            json.dumps(dict(version=2, columns=NAMES, **asdict(self)), indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path):
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        require(doc["version"] == 2 and tuple(doc["columns"]) == NAMES, "model schema mismatch")
        return cls(
            tuple(doc["disruptions"]),
            tuple(doc["service"]),
            doc["steps"],
            doc["target"],
            doc["half_life_us"],
        )


@dataclass(frozen=True)
class Outcome:
    # Count a session once, when first classified disrupted. Service is EXECUTED GPU-us.
    elapsed_us: int
    disruptions: int
    service_us: int

    def __post_init__(self):
        require(
            all(natural(x) for x in (self.elapsed_us, self.disruptions, self.service_us)),
            "bad outcome",
        )


@dataclass(frozen=True)
class Step:
    x: tuple[int, ...]
    outcome: Outcome
    anchor: tuple[int, ...]

    def __post_init__(self):
        require(isinstance(self.outcome, Outcome), "invalid outcome")
        for x in (self.x, self.anchor):
            require(
                type(x) is tuple
                and len(x) == len(NAMES)
                and all(natural(t) and t <= S for t in x)
                and x[len(LOCAL)] == S,
                "invalid features",
            )


@dataclass(frozen=True)
class Episode:
    policy: Critic
    steps: tuple[Step, ...]
    # None means a real terminal event. A censored log needs the next observed state and its V6 action.
    bootstrap: tuple[int, ...] | None = None

    def __post_init__(self):
        require(
            type(self.steps) is tuple
            and self.steps
            and all(isinstance(x, Step) for x in self.steps),
            "empty or invalid trajectory",
        )
        if self.bootstrap is not None:
            Step(self.bootstrap, Outcome(0, 0, 0), self.bootstrap)


def fit_reference(policy, episodes, *, half_life_us, learning_rate, iterations=1, immediate=False):
    """Fitted evaluation of Q^V6 followed by safe policy improvement in hybrid.py.
    Use measured cost of the executed action. At the observed next state evaluate
    its V6 allocation, not the exploratory next action. Every sweep freezes its
    bootstrap targets. None for half_life_us gives a finite-horizon undiscounted sum.
    """
    require(
        half_life_us is None or natural(half_life_us) and half_life_us > 0, "discount half-life"
    )
    require(
        isfinite(learning_rate)
        and 0 < learning_rate <= 1
        and natural(iterations)
        and iterations > 0,
        "fit config",
    )
    target = "immediate" if immediate else "reference"
    require(not immediate or half_life_us is None, "immediate control has no future discount")
    require(
        not policy.steps or (policy.target, policy.half_life_us) == (target, half_life_us),
        "cannot change objective in a fitted model",
    )
    episodes = tuple(episodes)
    require(episodes and all(isinstance(ep, Episode) for ep in episodes), "missing episodes")
    for _ in range(iterations):
        grad = [[0.0] * len(NAMES) for _ in range(2)]
        n = 0
        for ep in episodes:
            for t, row in enumerate(ep.steps):
                y = ep.steps[t + 1].anchor if t + 1 < len(ep.steps) else ep.bootstrap
                future = (0, 0) if immediate or y is None else policy.costs(y)
                current = policy.costs(row.x)
                o = row.outcome
                discount = 1 if half_life_us is None else exp2(-o.elapsed_us / half_life_us)
                phi = tuple(v / S for v in row.x)
                norm = fsum(v * v for v in phi)
                for h, cost in enumerate((o.disruptions, o.service_us / 1_000_000)):
                    delta = cost + (discount * future[h] - current[h]) / (S * Q)
                    for j, v in enumerate(phi):
                        grad[h][j] += delta * v / norm
                n += 1
        out = [
            tuple(w + round(Q * learning_rate * g / n) for w, g in zip(old, inc, strict=True))
            for old, inc in zip((policy.disruptions, policy.service), grad)
        ]
        policy = Critic(*out, steps=policy.steps + n, target=target, half_life_us=half_life_us)
    return policy
