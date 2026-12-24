"""Fail-closed evidence checks. These functions read counters and preregistered identities.
Neither the policy nor the learner receives a future event list or the evaluation ledger.
"""

from dataclasses import dataclass
from math import isfinite, isclose
from datetime import date
from scheduler import require, natural
from controls import ARMS


@dataclass(frozen=True)
class Split:
    # Keys for one site, with canonical source identifiers rather than arm-specific labels.
    days: frozenset[str]
    tasks: frozenset[str]
    seeds: frozenset[int]

    def __post_init__(self):
        require(
            all(type(x) is frozenset and x for x in (self.days, self.tasks, self.seeds)),
            "empty split",
        )
        require(all(date.fromisoformat(d).isoformat() == d for d in self.days), "noncanonical date")
        require(
            all(isinstance(t, str) and t for t in self.tasks)
            and all(natural(x) for x in self.seeds),
            "invalid IDs",
        )


def validate_split(train, validation, test, *, exposed, hazard_last_day, blind):
    partitions = (train, validation, test)
    require(type(blind) is bool, "specify historical or blind")
    require(
        date.fromisoformat(hazard_last_day) < date.fromisoformat(min(train.days)),
        "risk fit looks ahead",
    )
    for i, x in enumerate(partitions):
        for y in partitions[i + 1 :]:
            require(max(x.days) < min(y.days), "date order or overlap")
            require(x.tasks.isdisjoint(y.tasks), "same task family appears in two splits")
            require(x.seeds.isdisjoint(y.seeds), "shared random stream")
    if blind:
        require(test.days.isdisjoint(exposed), "historical dates cannot be labelled blind")
    return "blind-eligible" if blind else "historical-replay"


def outcome(sim, end):
    """Reconstruct the two costs and the all-cause guardrail from the final call table.
    Keep delivered-call and offered-session populations separate. They need not match.
    """
    w = sim.W
    require(
        end == w["t_end"] and end >= w["m1"] > w["m0"] and getattr(sim, "now", end) <= end,
        "wrong drain boundary",
    )
    require(not sim.ev or sim.ev[0][0] > end, "unprocessed event in measurement or drain")
    require(sim.meter_t <= end, "meter looks ahead")
    meter = sim.meter(end)
    calls = [c for c in sim.calls if w["m0"] <= c[0] < w["m1"]]
    require(len(sim.index) == len(sim.calls) and set(sim.index) <= sim.demands, "invalid call keys")
    require(set(sim.index.values()) == set(range(len(sim.calls))), "ambiguous call index")
    require(all(sim.calls[ix][5] == sid for (sid, k), ix in sim.index.items()), "wrong session")
    seen = {c[5] for c in calls}
    offered = {s.id for s in sim.S.values() if w["m0"] <= s.t0 < w["m1"]}
    require(seen and offered, "empty scored population")
    late = set()
    affected_late = set()
    for t, cls, pre, hit, stall, sid in calls:
        require(isfinite(pre) and isfinite(stall) and min(pre, stall) >= 0, "invalid duration")
        if pre + stall > w["slo"]:
            late.add(sid)
            if hit:
                affected_late.add(sid)
    missing = sim.demands - set(sim.index)
    pending = {(s, k) for s, k in missing if w["m0"] <= sim.S[s].call_t < w["m1"]}
    unfinished = {i for i in offered if sim.S[i].state != "done"}
    # Include a scored interrupted decode even when its prefill was already logged.
    incomplete_decode = {
        s.id for s in sim.S.values() if s.state == "intr" and w["m0"] <= s.call_t < w["m1"]
    }
    denied = {i for i in offered if i not in sim.wait}
    require(
        affected_late == sim.affected_late and len(affected_late) == meter.disrupted,
        "disruption reward mismatch",
    )
    require(
        isclose(sim.gpu_sb, meter.executed_us / 1e6, rel_tol=1e-9, abs_tol=2e-6),
        "executed service meter mismatch",
    )
    require(
        sim.mass == sum(sum(h.sb.values()) for h in sim.live.values()), "standby ledger mismatch"
    )
    require(
        sim.primary_tokens == sum(sum(h.prim.values()) for h in sim.live.values()),
        "primary ledger mismatch",
    )
    require(
        0 <= sim.mass <= int(sim.P["limit"] * len(sim.live) * sim.g.cap), "fleet quota exceeded"
    )
    require(
        all(sim.free(h, False) >= 0 for h in sim.live.values()) and sim.peak <= sim.g.cap,
        "device overcommit",
    )
    require(
        sim.diag["reserved_work_us"] == sum(sim.work_us.values()) and sim.credit >= 0,
        "service or credit ledger",
    )
    require(sim.diag["created"] == sim.created, "creation ledger")
    require(sim.diag["batches"] == sum(sim.choices.values()), "unclassified decision")
    require(sim.gpu_sb <= sim.fleet_area + 1e-5 and sim.fleet_area > 0, "invalid fleet area")
    return dict(
        arm=sim.arm,
        seen=len(seen),
        offered=len(offered),
        disrupted=len(affected_late),
        disruption_per_10k=10000 * len(affected_late) / len(seen),
        any_late_or_unfinished=len((late & offered) | unfinished | denied),
        issued_not_scored=len(pending),
        unfinished=len(unfinished),
        denied=len(denied),
        unresolved_decode=len(incomplete_decode),
        complete=not (pending or unfinished or denied or incomplete_decode),
        executed_hours=meter.executed_us / 3_600_000_000,
        planned_us=sum(sim.work_us.values()),
        offered_ids=frozenset(offered),
        seen_ids=frozenset(seen),
        goodput_per_gpu_hour=sum(c[2] + c[4] <= w["slo"] for c in calls) * 3600 / sim.fleet_area,
        decisions=dict(sim.choices),
        counts=dict(sim.diag),
        offer_cpu_ns=sim.offer_cpu_ns,
        scan_cpu_ns=getattr(sim, "scan_cpu_ns", 0),
    )


@dataclass(frozen=True)
class Record:
    block: str  # site, day group, profile, seed, load, SLO, and pressure setting
    inputs: str  # policy-free request, notice and availability fingerprint
    protocol: str  # frozen common settings including the trigger, contract and placement
    outcome: dict

    def __post_init__(self):
        require(
            all(type(s) is str and s for s in (self.block, self.inputs, self.protocol)),
            "missing provenance",
        )


def paired(rows, expected_blocks, arms=ARMS):
    """Audit a mechanism panel. Timer or placement changes belong in a different panel."""
    arms = tuple(arms)
    expected_blocks = tuple(expected_blocks)
    require(
        len(arms) >= 2 and len(set(arms)) == len(arms) and set(arms) <= set(ARMS),
        "invalid treatments",
    )
    require(
        expected_blocks and len(expected_blocks) == len(set(expected_blocks)),
        "missing or duplicate block plan",
    )
    table = {b: {} for b in expected_blocks}
    for row in rows:
        arm = row.outcome["arm"]
        require(
            row.block in table and arm in arms and arm not in table[row.block],
            "unplanned or repeated cell",
        )
        table[row.block][arm] = row
    findings = []
    for block, group in table.items():
        require(set(group) == set(arms), "missing arm, keep as incomplete")
        require(len({r.inputs for r in group.values()}) == 1, "unpaired workload")
        require(
            len({r.protocol for r in group.values()}) == 1,
            "changed resource, clock, placement or contract",
        )
        require(
            len({r.outcome["offered_ids"] for r in group.values()}) == 1,
            "changed offered population",
        )
        if len({r.outcome["seen_ids"] for r in group.values()}) > 1:
            findings.append((block, "scored population changed"))
        for arm, r in group.items():
            out = r.outcome
            if not out["complete"]:
                findings.append((block, arm + " has censoring"))
            if out["decisions"].get("invalid-proposal", 0):
                findings.append((block, arm + " has invalid proposals"))
            if arm in ("one_step", "v7") and any(
                out["decisions"].get(s, 0) for s in ("cold", "exploration", "v6-only")
            ):
                findings.append((block, arm + " incorrect evaluation mode"))
            if arm == "v7" and out["decisions"].get("learned", 0) == 0:
                findings.append((block, "no learned replacements"))
    return findings


def hardware_trial(
    *,
    committed,
    restored,
    submitted,
    published,
    reused,
    cut,
    first,
    log_version,
    recovered_version,
    mode,
    hosts,
    process_lost=False,
    real_kill=False,
):
    """Classify one externally supplied recovery record. No clocks are synthesized."""
    require(mode in ("local", "cross_host"), "unknown execution mode")
    require(
        type(committed) is tuple and len(committed) > 0 and restored == committed,
        "committed tokens differ",
    )
    require(
        natural(published)
        and natural(submitted)
        and natural(reused)
        and reused <= published <= submitted <= len(committed),
        "in-flight prefix counted",
    )
    require(isfinite(first) and isfinite(cut) and first >= cut, "bad recovery clock")
    require(log_version == recovered_version and natural(log_version), "stale recovery epoch")
    require(len(hosts) == 2 and all(type(h) is str and h for h in hosts), "missing host identity")
    if mode == "cross_host":
        require(hosts[0] != hosts[1], "single host cannot substantiate cross-host claim")
    if process_lost:
        require(real_kill, "logical fencing labelled as process exit")
    return first - cut
