"""Bindings for a single controlled replay block. No workloads run when imported."""

from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
import json
from math import isfinite
from bridge import event_engine
from hybrid import Limits, ErrorBound
from scheduler import require, natural
from envelope import Slack
from controls import ARMS
from evidence import Record
from learning import Critic


def fingerprint(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def version():
    here = Path(__file__).resolve().parent
    files = (
        "study",
        "anytime",
        "protocol",
        "bridge",
        "worker",
        "v5_adapter",
        "scheduler",
        "controls",
        "envelope",
        "hybrid",
        "learning",
        "episode",
        "evidence",
    )
    return fingerprint({k: sha256((here / (k + ".py")).read_bytes()).hexdigest() for k in files})


@dataclass(frozen=True)
class Protocol:
    intervals: tuple[Slack, ...]
    risk_seconds: int
    memory_fraction: float
    training_id: str
    base_id: str
    window_us: int = 0
    timer_us: int | None = None
    phase_us: int = 0
    limits: Limits = Limits()
    error: ErrorBound = ErrorBound()

    def __post_init__(self):
        require(
            type(self.intervals) is tuple
            and self.intervals
            and all(isinstance(x, Slack) for x in self.intervals),
            "missing recovery contract",
        )
        require(natural(self.risk_seconds) and self.risk_seconds > 0, "missing risk horizon")
        require(
            isfinite(self.memory_fraction) and 0 <= self.memory_fraction <= 1,
            "invalid memory share",
        )
        require(
            all(type(k) is str and k for k in (self.training_id, self.base_id)),
            "missing version identity",
        )
        require(
            natural(self.window_us)
            and natural(self.phase_us)
            and (
                self.timer_us is None
                and not self.phase_us
                or natural(self.timer_us)
                and self.timer_us > self.phase_us
                and not self.window_us
            ),
            "invalid trigger",
        )

    def bind(
        self, base, job_type, arm, *, model=None, training_seed=None, explore_bp=0, planner=None
    ):
        require(arm in ARMS, "unrecognized treatment")
        require(
            model is None or isinstance(model, Critic) and model.half_life_us is None,
            "panel for cumulative costs cannot use a discounted target",
        )
        return event_engine(
            base,
            job_type,
            contract=self.intervals,
            risk_seconds=self.risk_seconds,
            limits=self.limits,
            arm=arm,
            window_us=self.window_us,
            timer_us=self.timer_us,
            phase_us=self.phase_us,
            error=self.error,
            model=model,
            training_seed=training_seed,
            explore_bp=explore_bp,
            planner=planner,
        )

    def policy(self, engine, arm):
        require(arm in ARMS, "invalid arm")
        # Match, eager recovery, common notice policy and priority, original standby path disabled.
        original = engine.P("controlled-" + arm, "match", "eager", "eager", "edf", "none", True)
        return dict(original, limit=self.memory_fraction)

    def identity(self, w):
        require(
            w.get("budgeted") and not w.get("adaptive_scan"),
            "uncontrolled legacy admission or scan",
        )
        require(
            w["agent_frac"] == 1 and w["trace"] != "legacy",
            "mixed traffic needs an audited primary reservation model",
        )
        require(
            w["t_start"] <= w["t_arr0"] <= w["t_arr1"] <= w["m1"] <= w["t_end"] and w["slo"] > 0,
            "invalid workload timeline",
        )
        require(
            max(it.upper_us for it in self.intervals) <= round(w["slo"] * 1e6),
            "contract exceeds end-to-end allowance",
        )
        require(
            w.get("allow", self.memory_fraction) == self.memory_fraction,
            "memory treatment mismatch",
        )
        return fingerprint(dict(engine=version(), configuration=asdict(self), workload=w))

    def capture(self, sim, block, policy_free_input):
        require(sim.recorder is None and sim.arm in ARMS, "training cannot be an evaluation arm")
        require(sim.protocol_spec == self, "policy protocol mismatch")
        require(
            sim.P["limit"] == self.memory_fraction
            and sim.P["name"] == "controlled-" + sim.arm
            and sim.P["place"] == "match"
            and sim.P["recover"] == "eager"
            and sim.P["hazard_user"],
            "wrong common policy",
        )
        require(sim.verified_outcome["arm"] == sim.arm, "treatment changed")
        require(
            isinstance(policy_free_input, str)
            and len(policy_free_input) == 64
            and all(c in "0123456789abcdef" for c in policy_free_input),
            "missing digest of offered arrivals and availability",
        )
        require(sim._frozen == self.identity(sim.W), "settings changed after admission")
        details = dict(
            sim.verified_outcome,
            fit_id=self.training_id,
            code_id=version(),
            weights=fingerprint(asdict(sim.behavior)) if sim.arm in ("one_step", "v7") else None,
        )
        return Record(block, policy_free_input, self.identity(sim.W), details)


class AgentCapacity:
    """Check actual reservation paths including the unchanged short-tick comparator."""

    def try_admit(self, s):
        require(
            s.cls == "agent"
            and self.bud(s, sum(s.calls[0][:2]) + 512) == self.W["agent_ctx_cap"] + 512,
            "unannounced output would affect admission",
        )
        return super().try_admit(s)

    def issue_call(self, s):
        x, o, _, reset, _ = s.calls[s.k]
        # The eager engine always defers a reset while s.rec is active.
        # It re-enters issue_call after recovery, then drops the old KV.
        waiting = reset and s.rec is not None and self.P["recover"] == "eager"
        compact = reset and s.rec is None and s.ready is None and s.xfer is None
        before = 0 if compact or waiting else s.ctx
        cap = self.W["agent_ctx_cap"]
        require(
            s.cls == "agent" and 0 <= s.ctx <= cap and before + x + o <= cap,
            "unannounced output would affect reservation",
        )
        result = super().issue_call(s)
        if waiting:
            require(s.pend, "reset was not deferred")
        return result

    def start_gen(self, s):
        require(s.ctx + s.calls[s.k][1] <= self.W["agent_ctx_cap"], "decode over cap")
        return super().start_gen(s)


def attach(spec, base, job_type, arm, **settings):
    """Checked wrapper. Retain sim.verified_outcome after the standard driver drains."""
    parent = spec.bind(base, job_type, arm, **settings)

    class Bound(AgentCapacity, parent):
        protocol_spec = spec

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._frozen = spec.identity(self.W)
            require(self.P.get("limit") == spec.memory_fraction, "pool share mismatch")

    return Bound
