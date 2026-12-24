"""Opt-in mixin for the local v5 event model. Does not import or launch a workload.

class Controller(CertifiedDispatch, ExistingSimulatorClass):
    def recovery_envelope(self, s, h):
        return (...)  # Slack objects from the declared service contract

Keep the original admissions/placement/credits. Replace only the handling of booked
standby chunks. Never inspect simulated departure times, subsequent prompts or outputs.
"""

from collections import deque
from dataclasses import dataclass
from scheduler import Resources, require
from worker import Request, Condition, Snapshot, compile_chain, prepare
from envelope import expand_snapshot, best_prefix


@dataclass
class Pending:
    order: deque
    stamp: tuple


class CertifiedDispatch:
    solver_states = 50000
    solver_edges = 300000

    def recovery_envelope(self, s, h):
        raise NotImplementedError("Declare the append and slack domain before admission.")

    def _initialize_certificates(self):
        if not hasattr(self, "_dispatch"):
            self._dispatch = {}
            self._serial = 0
            self._recovering = {}
            self._boundaries = {}
            self._cuts = {}
            self.certificates = 0
            self.fallbacks = 0

    def _stamp(self, h):
        return tuple(
            sorted(
                (
                    id(j),
                    j.sid,
                    j.p0,
                    j.done,
                    j.n,
                    j.ep,
                    j.dl,
                    self.S[j.sid].ctx,
                    self.S[j.sid].epoch,
                    self.S[j.sid].host,
                    self.S[j.sid].sb,
                    self.S[j.sid].k,
                    h.sb.get(j.sid),
                    j.seq,
                )
                for j in h.q
                if j.kind == "sb"
            )
        )

    def _compile(self, h, q):
        self._serial += 1
        requests = []
        envelopes = {}
        for j in q:
            s = self.S[j.sid]
            # A simulator identity binds the session, turn and owner. No token text is available here.
            key = str(s.id)
            req = Request(
                key,
                str(s.host),
                s.epoch,
                f"{s.id}/{s.k}/{s.epoch}/{s.ctx}",
                s.ctx,
                j.p0 + j.done,
                h.sb[s.id],
                j.p0 + j.n,
                (Condition(0, 0),),
            )
            requests.append(req)
            envelopes[key] = tuple(self.recovery_envelope(s, h))
        snap = Snapshot(
            str(h.id),
            self._serial,
            tuple(requests),
            Resources(0, 0, 0),
            self.W["sb_chunk"],
            512,
            round(self.W["beta_pre"] * 1_000_000),
        )
        snap = expand_snapshot(snap, self.g, envelopes)
        chains = tuple(compile_chain(snap, r, self.g) for r in snap.requests)
        # All memory and credits have already been debited by v5. Charge zero incremental
        # reservation here. The only remaining allowance is exactly the queued work.
        available = sum(sum(c.job.work) for c in chains)
        from dataclasses import replace

        snap = replace(snap, free=Resources(available, 0, 0))
        original = tuple(i for i, c in enumerate(chains) for _ in c.job.work)
        ticket = prepare(
            snap, self.g, original, max_states=self.solver_states, max_edges=self.solver_edges
        )
        ticket.audit(self.g)
        return ticket

    def kick(self, h):
        if h.gone or h.run is not None or not h.q:
            return super().kick(h)
        self._initialize_certificates()
        # Foreground selection, in-flight work, scheduler discipline and worker eligibility
        # remain under the original engine. A new foreground event ends a frozen snapshot.
        if self.P["disc"] != "edf" or any(j.kind != "sb" for j in h.q):
            if not getattr(self, "preserve_bookings", False):
                self._dispatch.pop(h.id, None)
            return super().kick(h)
        if h.ngen > self.W["sb_max_gen"]:
            return super().kick(h)
        entry = self._dispatch.get(h.id)
        if getattr(self, "preserve_bookings", False):
            # Replaying an already charged batch must not switch the control arm to V6.
            # The bridge has fenced invalid jobs. A foreground pause cannot spend a ticket.
            require(entry is not None, "missing booked sequence")
            from collections import Counter

            remaining = Counter(id(j) for j in entry.order)
            block = self.W["sb_chunk"]
            expected = {id(j): (j.n - j.done + block - 1) // block for j in h.q}
            require(remaining == expected and len(expected) == len(h.q), "mutated pending batch")
            entry.stamp = self._stamp(h)
        if entry is None or entry.stamp != self._stamp(h):
            self._dispatch.pop(h.id, None)
            q = sorted(h.q, key=lambda j: (j.dl, j.seq))
            for j in q:
                s = self.S[j.sid]
                if (
                    self.op.get(j.sid) is not j
                    or s.sb != h.id
                    or s.host is None
                    or s.sb_len != j.p0 + j.done
                    or j.p0 + j.n > s.ctx
                    or not s.sb_busy
                    or j.sid not in h.sb
                    or h.sb[j.sid] < j.p0 + j.n + 512
                ):
                    return super().kick(h)
            ticket = self._compile(h, q)
            self.certificates += 1
            self.fallbacks += int(not ticket.result.exact)
            # Commit the shorter job lengths only after the independent check passes.
            # Do not refund service, shrink reservations or change promotion rights.
            for i, j in enumerate(q):
                n = ticket.result.chosen.lengths[i]
                if n == 0:
                    h.q.remove(j)
                    s = self.S[j.sid]
                    s.sb_busy = False
                    self.op.pop(j.sid, None)
                    self._cuts.pop(j.sid, None)
                else:
                    new_length = ticket.chains[i].positions[n] - j.p0
                    if new_length < j.n:
                        s = self.S[j.sid]
                        self._cuts[j.sid] = (j, s.ctx, s.epoch, s.host)
                    j.n = new_length
            entry = Pending(deque(q[i] for i in ticket.result.plan), ())
            self._dispatch[h.id] = entry
        if not entry.order:
            self._dispatch.pop(h.id, None)
            require(not h.q, "planned queue mismatch")
            return
        j = entry.order.popleft()
        require(any(x is j for x in h.q), "stale dispatch")
        # Only standby jobs are in the queue at this point. Preserve original sequence numbers.
        old_seq, old_dl = j.seq, j.dl
        j.seq, j.dl = -1, -1
        try:
            super().kick(h)
        finally:
            j.seq, j.dl = old_seq, old_dl
        require(h.run is j, "dispatcher did not honor certified order")
        if not entry.order:
            self._dispatch.pop(h.id, None)
        else:
            # Predict the queued state after this one chunk. On any discrepancy recompile.
            old_done = j.done
            j.done += min(self.W["sb_chunk"], j.n - j.done)
            more = j.done < j.n
            if more:
                h.q.append(j)
            try:
                entry.stamp = self._stamp(h)
            finally:
                if more:
                    h.q.pop()
                j.done = old_done

    def on_chunk(self, hid, arg):
        self._initialize_certificates()
        j, n = arg
        if (
            j.kind == "sb"
            and self.H[hid].run is j
            and self.op.get(j.sid) is j
            and self.S[j.sid].sb == hid
        ):
            pos = j.p0 + j.done
            current = self._boundaries.get(j.sid)
            if current is None or current[0] != hid or current[1][-1] != pos or pos == 0:
                current = (hid, [pos])
                self._boundaries[j.sid] = current
            current[1].append(pos + n)
            # A deliberate early stop must not immediately issue the discarded suffix.
            if j.done + n == j.n:
                self._just_finished = j
                try:
                    return super().on_chunk(hid, arg)
                finally:
                    self._just_finished = None
                    if self._cuts.get(j.sid, (None,))[0] is j:
                        self._cuts.pop(j.sid, None)
        return super().on_chunk(hid, arg)

    def sync_sb(self, s):
        j = getattr(self, "_just_finished", None)
        if (
            j is not None
            and j.sid == s.id
            and self.op.get(s.id) is j
            and getattr(self, "_cuts", {}).get(s.id) == (j, s.ctx, s.epoch, s.host)
        ):
            return
        return super().sync_sb(s)

    def session_lost(self, s, h):
        self._initialize_certificates()
        self._cuts.pop(s.id, None)
        data = self._boundaries.pop(s.id, None)
        if data is not None and data[0] == s.sb and data[1][-1] == s.sb_len:
            self._recovering[s.id] = data
        try:
            return super().session_lost(s, h)
        finally:
            self._recovering.pop(s.id, None)

    def after_state_ready(self, s):
        data = getattr(self, "_recovering", {}).get(s.id)
        if data and data[0] == s.host and s.kv == data[1][-1]:
            s.kv, _ = best_prefix(self.g, s.ctx, data[1])
        return super().after_state_ready(s)

    def drop_sb(self, s):
        if hasattr(self, "_boundaries"):
            self._boundaries.pop(s.id, None)
        if hasattr(self, "_cuts"):
            self._cuts.pop(s.id, None)
        return super().drop_sb(s)
