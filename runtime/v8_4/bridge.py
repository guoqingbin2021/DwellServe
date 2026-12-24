"""Opt-in event bridge for the adjacent simulator. Single threaded, EDF, budgeted mode.
No workload is imported. Call event_engine(engine.Sim, engine.Job, ...) to bind.
"""

from collections import Counter, deque
from math import floor, isfinite
from random import Random
from episode import Meter, Recorder
from hybrid import Limits, ErrorBound
from controls import control, ARMS
from time import process_time_ns
from evidence import outcome
from decimal import Decimal
from learning import Observed, Critic, S
from scheduler import Resources, natural, require
from worker import Condition, Snapshot, Request
from envelope import Slack, expand_snapshot
from v5_adapter import CertifiedDispatch, Pending


def fraction(x, y):
    if y <= 0:
        return S
    return min(S, max(0, round(x / y * S)))


def event_engine(
    base,
    job_type,
    *,
    contract,
    risk_seconds,
    model=None,
    limits=Limits(),
    training_seed=None,
    explore_bp=0,
    error=ErrorBound(),
    arm=None,
    window_us=0,
    timer_us=None,
    phase_us=0,
    max_defer_us=None,
    planner=None,
):
    """Bind constants ex ante. Use the base policy with standby='none', EDF and P['limit'].
    Inference has no random branch. A training seed enables online trajectory collection.
    """
    contract = tuple(contract)
    require(
        contract and all(isinstance(x, Slack) for x in contract), "declare the recovery contract"
    )
    require(isfinite(risk_seconds) and risk_seconds > 0, "risk horizon")
    require(model is None or isinstance(model, Critic), "invalid model")
    require(
        natural(explore_bp)
        and explore_bp <= S
        and (training_seed is None and explore_bp == 0 or natural(training_seed)),
        "invalid training mode",
    )
    if arm is None:
        arm = "v7" if model is not None or training_seed is not None else "v6"
    require(arm in ARMS, "unknown controller")
    require(training_seed is None or arm == "v7", "collection is only for the joint learner")
    require(natural(window_us) and natural(phase_us), "bad event window")
    require(max_defer_us is None or natural(max_defer_us), "bad maximum queue age")
    require(
        (timer_us is None and phase_us == 0)
        or (natural(timer_us) and timer_us > phase_us and not window_us),
        "invalid periodic clock",
    )
    if arm in ("v7", "one_step"):
        require(
            training_seed is not None or model is not None and model.steps > 0,
            "do not evaluate an untrained model",
        )
        if model is not None:
            require(
                model.target == ("immediate" if arm == "one_step" else "reference"),
                "wrong model target",
            )
    else:
        require(model is None, "simple arm with learned checkpoint")
    policy = model if model is not None else Critic()

    class EventEngine(CertifiedDispatch, base):
        preserve_bookings = True
        solver_states = limits.states
        solver_edges = limits.edges

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._initialize_events()

        def _initialize_events(self):
            require(
                self.P["disc"] == "edf"
                and self.P["standby"] == "none"
                and self.W.get("budgeted")
                and 0 <= self.P["limit"] <= 1,
                "requires exclusive budgeted EDF admission",
            )
            self._initialize_certificates()
            self.pending_events = {}
            self.pending_at = {}
            self.work_us = {}
            self.arm = arm
            self.behavior = policy
            self.diag = Counter()
            self.offer_cpu_ns = 0
            self.scan_cpu_ns = 0
            self.clock_origin = self.W.get("t_arr0", self.W["t_start"])
            self.phase_us = phase_us
            self.next_tick = 0
            if timer_us is not None:
                self.push(self.clock_origin + phase_us / 1e6, "v7_tick", 0)
            self.wakeup = False
            self.choices = Counter()
            self.last_decision = None
            self.affected_late = set()
            self.service_seconds = 0.0
            self.meter_t = self.W["t_start"]
            self.on_standby = set()
            self.recorder = None if training_seed is None else Recorder(policy)
            self.policy_rng = None if training_seed is None else Random(training_seed)

        def run(self, t_end):
            require(t_end == self.W["t_end"], "validate only a complete drain window")
            super().run(t_end)
            if planner is not None and hasattr(planner, "audit"):
                a, b = planner.audit()
                require(
                    b.work == sum(self.work_us.values()) and b.credits == self.created,
                    "bank differs from physical debits",
                )
                self.diag["reference_us"] = a.work
                self.diag["reference_starts"] = a.credits
                self.diag["charged_increments"] = b.memory
                self.diag["reference_increments"] = a.memory
            self.verified_outcome = outcome(self, t_end)
            return self

        def recovery_envelope(self, s, h):
            return contract

        def _integrate(self, t):
            # Integrate only elapsed portions, including interrupted chunks, with no
            # use of booked duration, future departure time or future event contents.
            a = max(self.meter_t, self.W["m0"])
            b = min(t, self.W["m1"])
            if b > a:
                self.service_seconds += (b - a) * len(self.on_standby)
            self.meter_t = max(self.meter_t, t)

        def meter(self, t):
            self._integrate(t)
            return Meter(
                round((t - self.W["t_start"]) * 1e6),
                len(self.affected_late),
                round(self.service_seconds * 1e6),
            )

        def _late(self, s):
            t, _, delay, affected, stall, sid = self.calls[self.index[s.id, s.k]]
            if affected and self.W["m0"] <= t < self.W["m1"] and delay + stall > self.W["slo"]:
                self.affected_late.add(sid)

        def log(self, s, aff):
            super().log(s, aff)
            self._late(s)

        def resume_gen(self, s):
            super().resume_gen(s)
            self._late(s)

        def kick(self, h):
            self._integrate(self.now)
            if not h.gone and h.run is None:
                self._clean_queue(h)
            super().kick(h)
            if h.run is not None and h.run.kind == "sb":
                self.on_standby.add(h.id)
            else:
                self.on_standby.discard(h.id)

        def _valid_job(self, h, j):
            s = self.S.get(j.sid)
            return (
                s is not None
                and self.op.get(j.sid) is j
                and s.sb == h.id
                and s.sb_busy
                and s.host is not None
                and s.host != h.id
                and s.epoch == j.ep
                and s.state != "done"
                and s.sb_len == j.p0 + j.done
                and j.p0 + j.n <= s.ctx
                and h.sb.get(j.sid, 0) >= j.p0 + j.n + 512
                and not h.leaving
                and not h.gone
            )

        def _cancel(self, h, j):
            self.diag["fenced_chunks"] += 1
            s = self.S.get(j.sid)
            if self.op.get(j.sid) is j:
                self.op.pop(j.sid, None)
                if s is not None and s.sb == h.id:
                    self.drop_sb(s)
            h.q = [x for x in h.q if x is not j]

        def _clean_queue(self, h):
            for j in tuple(h.q):
                if j.kind == "sb" and not self._valid_job(h, j):
                    self._cancel(h, j)
            entry = self._dispatch.get(h.id)
            if entry is not None:
                active = {id(j) for j in h.q if j.kind == "sb"}
                entry.order = deque(j for j in entry.order if id(j) in active)
                if not entry.order:
                    self._dispatch.pop(h.id, None)

        def drop_sb(self, s):
            self.op.pop(s.id, None)
            super().drop_sb(s)

        def reconcile(self):
            limit = floor(self.P["limit"] * len(self.live) * self.g.cap)
            if self.mass > limit:
                # Identical rule in every mechanism arm. Running work remains charged.
                victims = sorted((sz, sid) for h in self.live.values() for sid, sz in h.sb.items())
                for _, sid in victims:
                    if self.mass <= limit:
                        break
                    self.drop_sb(self.S[sid])
                    self.evictions += 1
                    self.diag["shrink_evictions"] += 1
            require(0 <= self.mass <= limit, "standby memory after shrink")

        def session_lost(self, s, h):
            prior = s.sb
            done = s.sb_len
            super().session_lost(s, h)
            if prior is not None and s.host == prior:
                self.diag["warm_promotion" if done and s.kv else "empty_promotion"] += 1

        def on_chunk(self, hid, arg):
            self._integrate(self.now)
            if (
                self.H[hid].run is arg[0]
                and arg[0].kind == "sb"
                and self._valid_job(self.H[hid], arg[0])
            ):
                require(
                    arg[1] == min(self.W["sb_chunk"], arg[0].n - arg[0].done),
                    "incorrect completion length",
                )
            if self.H[hid].run is arg[0]:
                self.on_standby.discard(hid)
            j, n = arg
            if self.H[hid].run is j and j.kind == "sb":
                if not self._valid_job(self.H[hid], j):
                    self._cancel(self.H[hid], j)

            super().on_chunk(hid, arg)
            self._wake()

        def on_hdep(self, hid, arg):
            self._integrate(self.now)
            self.on_standby.discard(hid)
            self._dispatch.pop(hid, None)
            super().on_hdep(hid, arg)
            self.reconcile()
            self._wake()

        def on_harr(self, hid, arg):
            super().on_harr(hid, arg)
            self._wake()

        def on_gend(self, sid, ep):
            super().on_gend(sid, ep)
            s = self.S.get(sid)
            if s is not None and s.epoch == ep and s.state == "think" and s.sb is not None:
                self.insure(s)
            self._wake()

        def _wake(self):
            if timer_us is None and self.pending_events and not self.wakeup:
                self.wakeup = True
                self.push(self.now + window_us / 1e6, "v7_offer", 0)

        def on_v7_tick(self, number, unused):
            require(timer_us is not None and number == self.next_tick, "wrong periodic event")
            self.next_tick += 1
            self.diag["control_ticks"] += 1
            start = process_time_ns()
            # Periodic controls scan the full eligible active set.
            for s in tuple(self.active.values()):
                self.insure(s)
            self.scan_cpu_ns += process_time_ns() - start
            self.on_v7_offer(0, None)
            t = self.clock_origin + (phase_us + self.next_tick * timer_us) / 1e6
            if t <= self.W["t_end"]:
                self.push(t, "v7_tick", self.next_tick)

        def _forget(self, sid):
            self.pending_events.pop(sid, None)
            self.pending_at.pop(sid, None)

        def insure(self, s):
            # Called at input commit. A pending item is an identity, never a prediction.
            if s.host is None or s.sb_busy or s.ctx <= s.sb_len:
                return
            if self.pending_events.get(s.id) != (s.epoch, s.host):
                self.pending_at[s.id] = self.now
            self.pending_events[s.id] = (s.epoch, s.host)
            self._wake()

        def sync_sb(self, s):
            # A deliberate early stop is a completed decision. A new commit can extend it.
            j = getattr(self, "_just_finished", None)
            if j is not None and self._cuts.get(s.id) == (j, s.ctx, s.epoch, s.host):
                return
            self.insure(s)

        def _idle(self, h):
            return (
                h.present
                and not h.gone
                and not h.leaving
                and h.run is None
                and not h.q
                and h.ngen <= self.W["sb_max_gen"]
            )

        def _legal(self, h, s):
            return (
                self._idle(h)
                and s.host in self.live
                and h.id != s.host
                and not self.H[s.host].leaving
                and not s.sb_busy
                and s.state != "done"
                and s.id not in h.prim
                and s.sb in (None, h.id)
                and s.ctx > s.sb_len
                and (s.sb == h.id) == (s.id in h.sb)
                and self.free(h, True) >= self.bud(s, s.ctx + 512)
            )

        def on_v7_offer(self, _, unused):
            start = process_time_ns()
            try:
                return self._offer()
            finally:
                self.offer_cpu_ns += process_time_ns() - start

        def _offer(self):
            self.wakeup = False
            if self.admit_q:
                return
            groups = {}
            for sid, stamp in tuple(self.pending_events.items()):
                s = self.active.get(sid)
                if s is None or stamp != (s.epoch, s.host) or s.sb_busy or s.ctx <= s.sb_len:
                    self._forget(sid)
                    continue
                if (
                    max_defer_us is not None
                    and self.now - self.pending_at[sid] > max_defer_us / 1e6
                ):
                    self._forget(sid)
                    self.diag["deferred_expired"] += 1
                    continue
                choices = [h for h in self.live.values() if self._legal(h, s)]
                if not choices:
                    continue
                # Placement is outside the proof. Use the same deterministic rule in each arm.
                h = min(choices, key=lambda x: (-self.free(x, False), x.id))
                groups.setdefault(h.id, []).append(s)
            self._claimed = set(groups)
            for hid in sorted(groups):
                # Each group reads the balances left by earlier groups. No duplicated pool.
                batch = sorted(groups[hid], key=lambda s: (s.ctx, s.id))
                self.admit_batch(self.H[hid], batch)
                for s in batch:
                    self._forget(s.id)

        def _prior(self, h, s):
            data = self._boundaries.get(s.id)
            if data is None:
                return ()
            require(data[0] == h.id and data[1][-1] == s.sb_len, "unverified existing prefix")
            return tuple(data[1][:-1])

        def admit_batch(self, h, batch):
            require(
                batch and not self.admit_q and all(self._legal(h, s) for s in batch), "stale batch"
            )
            require(len({s.id for s in batch}) == len(batch), "duplicate candidate")
            require(all(self.active.get(s.id) is s for s in batch), "stale identity")
            self._serial += 1
            self.credit_available()
            bucket = int((self.now - self.W["t_start"]) // 30)
            work_limit = int(
                Decimal(str(self.W.get("work_frac", 0.12))) * 30_000_000 * len(self.live)
            )
            work_used = self.work_us.get(bucket, 0)
            require(
                abs(self.budget_use.get(bucket, 0.0) * 1e6 - work_used) < 1e-4,
                "two writers to work budget",
            )
            mem_limit = floor(self.P["limit"] * len(self.live) * self.g.cap)
            room = self.free(h, False)
            free = Resources(
                max(0, work_limit - work_used),
                max(0, min(room, mem_limit - self.mass)),
                max(0, floor(self.credit)),
            )
            req = tuple(
                Request(
                    str(s.id),
                    str(s.host),
                    s.epoch,
                    f"{s.id}/{s.k}/{s.epoch}/{s.ctx}",
                    s.ctx,
                    s.sb_len,
                    h.sb.get(s.id, 0),
                    s.ctx,
                    (Condition(0, 0),),
                    self._prior(h, s),
                )
                for s in batch
            )
            snap = Snapshot(
                str(h.id),
                self._serial,
                req,
                free,
                self.W["sb_chunk"],
                512,
                round(self.W["beta_pre"] * 1_000_000),
            )
            snap = expand_snapshot(snap, self.g, {r.key: contract for r in req})

            def risk(host):
                return round(S * self.risk(host, [risk_seconds]))

            obs = Observed(
                snap.revision,
                tuple(risk(self.H[s.host]) for s in batch),
                tuple(s.state == "gen" for s in batch),
                risk(h),
                fraction(h.ngen, max(1, self.W["sb_max_gen"])),
                fraction(
                    sum(self.backlog(self.H[s.host]) for s in batch), len(batch) * self.W["slo"]
                ),
                (
                    fraction(work_used, work_limit),
                    max(fraction(self.mass, mem_limit), fraction(self.g.cap - room, self.g.cap)),
                    S - fraction(self.credit, self.W["sb_per_tick"]),
                ),
                horizon=fraction(
                    self.W.get("t_end", self.W["m1"]) - self.now,
                    self.W.get("t_end", self.W["m1"]) - self.W["t_start"],
                ),
                bucket=fraction(30 - (self.now - self.W["t_start"]) % 30, 30),
                recovering=fraction(
                    sum(x.rec is not None for x in self.active.values()), len(self.active)
                ),
                keys=tuple(r.key for r in req),
            )
            seed = None
            if self.policy_rng is not None and self.policy_rng.randrange(S) < explore_bp:
                seed = self.policy_rng.getrandbits(64)
            if planner is not None:
                choice = planner(bucket, snap, self.g, obs, policy, seed)
                require(
                    choice.ticket.snapshot == snap and choice.anchor.snapshot == snap,
                    "stale planner result",
                )
                proof = getattr(choice, "bound", None)
                if proof is not None:
                    self.diag["bound_" + proof.stopped] += 1
                    self.diag["positive_gap"] += int(proof.gap > 0)
                    self.diag["max_gap"] = max(self.diag["max_gap"], proof.gap)
                self.diag["rescued_zero"] += int(
                    not choice.ticket.reference and bool(choice.ticket.result.plan)
                )
                self.diag["beyond_reference"] += int(
                    not choice.ticket.result.chosen.used.fits(choice.ticket.result.incumbent.used)
                )
            elif training_seed is not None and not policy.steps and seed is None:
                choice = control("v6", snap, self.g, obs, limits=limits)
            else:
                choice = control(
                    arm,
                    snap,
                    self.g,
                    obs,
                    policy if arm in ("one_step", "v7") else None,
                    limits=limits,
                    seed=seed,
                    error=error,
                )
            if planner is not None and hasattr(planner,"route"):
                h,choice=planner.route(h,batch,choice,bucket,obs,self._claimed)
                require(choice.ticket.snapshot.destination==str(h.id) and
                        choice.ticket.snapshot.requests==snap.requests and
                        all(self._legal(h,s) for s in batch),"unsafe route")
                self._claimed.add(h.id)
            ticket = choice.ticket
            ticket.audit(self.g)
            used = ticket.result.chosen.used
            require(used.fits(free), "pool overdraft")
            # Single simulator event. Build all objects before debiting or kicking a worker.
            jobs = {}
            targets = ticket.reservations()
            for i, (s, c, k) in enumerate(
                zip(batch, ticket.chains, ticket.result.chosen.lengths, strict=True)
            ):
                if k:
                    jobs[i] = job_type(
                        s.id, "sb", c.positions[k] - s.sb_len, s.sb_len, 1e18, self.nseq(), s.epoch
                    )
            if planner is not None and hasattr(planner, "commit"):
                planner.commit(bucket, choice)
            if self.recorder is not None:
                self.recorder.commit(choice, obs, self.meter(self.now), policy)
            self.choices[choice.status] += 1
            self.last_decision = choice
            self.credit -= used.credits
            self.mass += used.memory
            self.work_us[bucket] = work_used + used.work
            self.budget_use[bucket] = self.work_us[bucket] / 1e6
            require(
                self.credit >= 0
                and self.mass <= mem_limit
                and (
                    self.work_us[bucket] <= work_limit
                    or (used.work == 0 and work_used > work_limit)
                ),
                "budget violation",
            )
            self.diag["batches"] += 1
            self.diag["credit_blocked"] += int(
                not free.credits and any(r.reserved == 0 for r in req)
            )
            self.diag["no_space"] += int(not free.memory)
            self.diag["no_work"] += int(not free.work)
            self.diag["forced"] += int(choice.status == "forced")
            self.diag["fallback"] += int(
                choice.status.endswith("fallback") or choice.status == "invalid-proposal"
            )
            self.diag["empty_with_partial_room"] += int(
                not ticket.reference and any(c.job.step(0).fits(free) for c in ticket.chains)
            )
            self.diag["multi"] += int(len(batch) > 1)
            self.diag["candidates"] += len(batch)
            self.diag["zero_reference"] += int(not ticket.reference)
            self.diag["reallocated"] += int(
                ticket.result.chosen.lengths != choice.anchor.result.chosen.lengths
            )
            self.diag["changed_order_or_length"] += int(ticket.result.plan != ticket.reference)
            self.diag["reserved_work_us"] += used.work
            self.diag["created"] += used.credits
            self.diag["labels"] += choice.expanded
            self.diag["solver_states"] += ticket.result.states
            for i, j in jobs.items():
                s = batch[i]
                if s.sb is None:
                    self.created += 1
                    self.new_commit += 1
                else:
                    self.syncs += 1
                s.sb = h.id
                h.sb[s.id] = targets[str(s.id)]
                s.sb_busy = True
                self.op[s.id] = j
                if s.sb_len + j.n < s.ctx:
                    self._cuts[s.id] = (j, s.ctx, s.epoch, s.host)
                h.q.append(j)
            self.check(h)
            if jobs:
                self._dispatch[h.id] = Pending(
                    deque(jobs[i] for i in ticket.result.plan), self._stamp(h)
                )
                self.kick(h)
            return choice

    return EventEngine
