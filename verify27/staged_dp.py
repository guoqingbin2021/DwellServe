"""Staged handoff prototype for the frozen three-worker replay.

The frozen controller makes a binary choice at the loss window.  This module
keeps a confirmed warm prefix in a receiver-side staging ledger when an
immediate primary promotion would consume too much capacity.  A small integer
dynamic program chooses the set of prefixes that can be promoted now.  The
remaining staged prefixes are reconsidered after every completed worker round.

This is deliberately an instance-level wrapper.  The archived controller and
all accounting paths remain unchanged, so the prototype can be compared with
the frozen run without rewriting the archived package.
"""
from __future__ import annotations

import math
import types
from collections import defaultdict
from contextlib import nullcontext
from unittest.mock import patch


CAP = 26000
FULL = 12512
EXTRA = 512
TURN = 3000


def _recovery_class(sim):
    for cls in type(sim).__mro__:
        if cls.__module__ == "admission" and cls.__name__ == "Recovery":
            return cls
    raise RuntimeError("frozen admission.Recovery class not found")


def _physical(h, sid, request):
    """Physical primary-capacity check used only by the staged branch."""
    return (
        0 < request <= FULL
        and len(set(h.prim) | {sid}) <= 3
        and sum(h.prim.values()) - h.prim.get(sid, 0) + request <= CAP
    )


def _eta(sim, s, h, start):
    """Conservative recovery estimate in seconds from an already staged prefix."""
    missing = max(0, s.ctx - start)
    if h.ngen:
        replay = sim.g.t_pre(missing, start)
    else:
        replay = sim.g.t_replay(missing, start)
    return sim.backlog(h) + replay + sim.rate


def _target(sim, s, h, start):
    """Smallest safe primary reservation for a staged warm prefix."""
    # The target covers the confirmed prefix, the currently interrupted turn,
    # and the extra workspace.  It is bounded by the engine's full cap.
    need = max(start, s.ctx + TURN + EXTRA)
    # A short prefix can be resumed with the next committed turn.  If the
    # context itself is larger than the turn bound, preserve it.
    need = min(FULL, need)
    return int(need)


def _dp_select(sim, candidates, h):
    """Select immediate promotions under receiver memory and slot capacity.

    Each candidate consumes only the incremental primary memory because its
    confirmed prefix is already resident in ``h.sb``.  The state is
    ``(extra_memory, selected_count)``.  Value is remaining slack after a
    conservative recovery estimate, with a small tie-break for longer
    confirmed prefixes.
    """
    if not candidates:
        return set()
    occupied = sum(h.prim.values()) + sum(h.sb.values())
    room = CAP - occupied
    # A receiver admits at most one new lost session in a dispatch round.  A
    # later completed turn releases the one-turn lease and triggers the next
    # staged promotion.  This protects foreground decode from a burst of
    # simultaneous promotions while still using the full physical capacity
    # over time.
    slots = min(1, max(0, 3 - len(h.prim)))
    if room <= 0 or slots <= 0:
        return set()
    # dp[(memory, count)] = (value, tuple(candidate indices))
    dp = {(0, 0): (0.0, ())}
    for idx, item in enumerate(candidates):
        sid, s, start, target, eta, slack = item
        extra = max(0, target - start)
        value = max(-1e6, slack - eta) + 1e-3 * start
        nxt = dict(dp)
        for (used, count), (oldv, oldsel) in dp.items():
            nu, nc = used + extra, count + 1
            if nu > room or nc > slots:
                continue
            nv = oldv + value
            old = nxt.get((nu, nc))
            if old is None or nv > old[0]:
                nxt[(nu, nc)] = (nv, oldsel + (idx,))
        dp = nxt
    best = max(dp.values(), key=lambda x: (x[0], len(x[1]), x[1]))
    return {candidates[i][0] for i in best[1] if best[0] > -1e5}


def install(sim):
    """Install the staged controller on one already constructed simulation."""
    if getattr(sim, "_staged_installed", False):
        return sim
    sim._staged_installed = True
    sim.staged = {}
    sim.stage_log = []
    recovery_cls = _recovery_class(sim)
    original_start = sim.start_recovery
    original_chunk = sim.on_chunk
    original_size_claim = sim.size_claim
    original_drop = sim.drop_sb
    original_call = sim.on_call

    def staged_start(self, s, urgent):
        # A staged prefix already occupies receiver-side memory.  Do not let
        # the ordinary cold path allocate a second primary before promotion.
        if s.id in self.staged:
            s.rec = None
            return
        return original_start(s, urgent)

    def staged_size_claim(self, s, h):
        key = getattr(self, "_staged_claim_target", None)
        if key is not None and key[0] == s.id and key[1] == h.id:
            return key[2]
        return original_size_claim(s, h)

    def promote(self, sid, hid, reason):
        item = self.staged.get(sid)
        if item is None:
            return False
        s = self.S[sid]
        h = self.H[hid]
        start = item["prefix"]
        alloc = item["alloc"]
        if s.sb != hid or hid not in self.live or h.leaving or not h.present:
            return False
        target = _target(self, s, h, start)
        if self.free(h, False) + alloc < target:
            return False
        if not _physical(h, sid, target):
            return False
        if len(h.prim) >= 3:
            return False
        # The prefix is moved atomically from the standby ledger to the
        # primary ledger.  The temporary physical check matches the frozen
        # one-turn loan safety rule.
        old_routing = getattr(self, "routing", False)
        old_claim = getattr(self, "claim", None)
        old_cold = getattr(self, "cold", False)
        old_incoming = getattr(self, "incoming", {}).get(sid)
        self.routing = True
        self.claim = hid
        self.cold = False
        self.incoming[sid] = target
        check = lambda b, i, n: _physical(b, i, n) if b is h and i == sid else self._staged_original_fits(b, i, n)
        try:
            with patch("elastic.fits", check), patch("rescue.fits", check):
                h.sb.pop(sid)
                self.mass -= alloc
                self.staged.pop(sid, None)
                s.sb = None
                s.sb_len = 0
                s.sb_busy = False
                s.host = hid
                s.kv = start
                s.rec = None
                self.reserve(h, s, target)
                self.after_state_ready(s)
            self.stage_log.append([self.now, "promote", sid, hid, start, target, reason])
            return True
        except Exception:
            # The branch is experimental.  Restore the staging ledger before
            # surfacing a genuine implementation failure.
            if sid not in h.sb:
                h.sb[sid] = alloc
                self.mass += alloc
            s.sb = hid
            s.sb_len = start
            s.host = None
            s.kv = 0
            self.staged[sid] = item
            raise
        finally:
            if old_incoming is None:
                self.incoming.pop(sid, None)
            else:
                self.incoming[sid] = old_incoming
            self.routing = old_routing
            self.claim = old_claim
            self.cold = old_cold

    def progress(self, reason="round"):
        # Recompute all receiver capacities.  Only a candidate whose predicted
        # pause fits the current remaining service budget is promoted.
        for hid in sorted({x["host"] for x in self.staged.values()}):
            h = self.H[hid]
            # Keep one recovery lease from turning a two-stream foreground
            # worker into a three-stream worker.  A staged candidate waits for
            # a foreground completion, which is the explicit handoff phase.
            if h.ngen >= 2:
                continue
            candidates = []
            for sid, item in self.staged.items():
                if item["host"] != hid:
                    continue
                s = self.S[sid]
                if s.sb != hid or s.state != "intr":
                    continue
                slack = self.admission_slack(s) - min(self.delays)
                eta = _eta(self, s, h, item["prefix"])
                target = _target(self, s, h, item["prefix"])
                if eta <= slack + 1e-9:
                    candidates.append((sid, s, item["prefix"], target, eta, slack))
            chosen = _dp_select(self, candidates, h)
            # A DP solution may contain more than one candidate.  Promotion is
            # sequential because the engine has one receiver dispatch point.
            for sid in sorted(chosen):
                if promote(self, sid, hid, reason):
                    break

    def flush(self):
        start_time = self.now
        entries, self.pending = sorted(self.pending, key=lambda x: x[0].id), []
        if not entries:
            return
        self.stage_log.append([self.now, "flush", len(entries), -1, 0, 0, "start"])
        valid = sorted((h for h in self.live.values() if h.present and not h.leaving), key=lambda h: h.id)
        self.stage_log.append([self.now, "valid", -1, -1, 0, len(valid), [h.id for h in valid], "scan"])
        groups = defaultdict(list)
        self.stage_log.append([self.now, "live", -1, -1, 0, len(self.live), list(self.live), "scan"])
        for s, _ in entries:
            self.stage_log.append([self.now, "candidate", s.id, s.sb if s.sb is not None else -1, s.sb_len, int(s.sb in self.live), int(self.H[s.sb] in valid) if s.sb is not None else -1, "scan"])
            if s.sb in self.live and s.sb_len > 0 and self.H[s.sb] in valid:
                groups[s.sb].append(s)
        immediate = set()
        for hid, ss in groups.items():
            h = self.H[hid]
            cand = []
            for s in ss:
                slack = self.admission_slack(s) - min(self.delays)
                eta = _eta(self, s, h, s.sb_len)
                target = _target(self, s, h, s.sb_len)
                cand.append((s.id, s, s.sb_len, target, eta, slack))
                self.stage_log.append([self.now, "score", s.id, hid, s.sb_len, round(eta, 6), round(slack, 6), "plan"])
            immediate |= _dp_select(self, cand, h)
        self.stage_log.append([self.now, "plan", -1, -1, len(immediate), len(groups), sorted(immediate), "plan"])
        # All warm candidates not selected for immediate promotion become
        # staged candidates.  Their already paid prefix stays in h.sb.
        staged_ids = set()
        for s, _ in entries:
            if s.id in immediate:
                continue
            if s.sb in groups and s.sb_len > 0:
                staged_ids.add(s.id)
        self.stage_log.append([self.now, "staged_ids", -1, -1, len(staged_ids), 0, sorted(staged_ids), "plan"])
        # Keep the original accounting and loss transition.  For a staged
        # candidate, temporarily hide the standby handle so the base engine
        # cannot promote it or release its ledger entry.
        for s, src in entries:
            is_stage = s.id in staged_ids
            is_immediate = s.id in immediate
            hid = s.sb
            prefix = s.sb_len
            saved = None
            if is_stage:
                saved = (s.sb, s.sb_len, self.H[hid].sb.get(s.id), self.mass)
                s.sb = None
                s.sb_len = 0
            try:
                if is_immediate:
                    # Pass the DP reservation through the same warm-promotion
                    # path used by the frozen controller, with a smaller
                    # physically feasible primary target.
                    target = _target(self, s, self.H[hid], prefix)
                    old_routing = getattr(self, "routing", False)
                    old_claim = getattr(self, "claim", None)
                    old_cold = getattr(self, "cold", False)
                    self.routing = True
                    self.claim = hid
                    self.cold = False
                    self._staged_claim_target = (s.id, hid, target)
                    check = lambda b, i, n: _physical(b, i, n) if b is self.H[hid] and i == s.id else self._staged_original_fits(b, i, n)
                    try:
                        with patch("elastic.fits", check), patch("rescue.fits", check):
                            super(recovery_cls, self).session_lost(s, src)
                    finally:
                        self._staged_claim_target = None
                        self.routing = old_routing
                        self.claim = old_claim
                        self.cold = old_cold
                else:
                    super(recovery_cls, self).session_lost(s, src)
            finally:
                if is_stage:
                    _, _, amount, _mass_before = saved
                    h = self.H[hid]
                    s.sb = hid
                    s.sb_len = prefix
                    h.sb[s.id] = amount
                    self.staged[s.id] = {"host": hid, "prefix": prefix, "alloc": amount, "created": self.now}
                    self.stage_log.append([self.now, "stage", s.id, hid, prefix, 0, "window"])
        self.dispatch.append((self.now, [(s.id, s.sb if s.sb is not None else -1) for s, _ in entries]))
        progress(self, "window")
        if self.scoring():
            self.c["staged_batches"] += 1
            self.c["staged_count"] += len(staged_ids)
            self.c["staged_solver_us"] += round((self.now - start_time) * 1e6)

    def on_chunk(self, hid, arg):
        ans = original_chunk(hid, arg)
        progress(self, "chunk")
        return ans

    def drop_sb(self, s):
        # A receiver departure or pressure reclaim must also remove the
        # controller's staging metadata.  The physical ledger remains owned by
        # the archived drop path.
        self.staged.pop(s.id, None)
        return original_drop(s)

    def on_call(self, sid, ep):
        if sid in self.staged:
            progress(self, "call")
            if sid in self.staged:
                drop_sb(self, self.S[sid])
        return original_call(sid, ep)

    # Preserve the original fits function for the promotion wrapper.
    import elastic as _elastic
    sim._staged_original_fits = _elastic.fits
    sim.size_claim = types.MethodType(staged_size_claim, sim)
    sim.start_recovery = types.MethodType(staged_start, sim)
    sim.flush = types.MethodType(flush, sim)
    sim.on_chunk = types.MethodType(on_chunk, sim)
    sim.drop_sb = types.MethodType(drop_sb, sim)
    sim.on_call = types.MethodType(on_call, sim)
    sim._staged_promote = types.MethodType(promote, sim)
    sim._staged_progress = types.MethodType(progress, sim)
    return sim

