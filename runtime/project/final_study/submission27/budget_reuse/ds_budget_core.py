"""Two decisions for the full-extension, non-repair configuration. Python stdlib."""
from math import floor, inf, isfinite

# One fixed admission fraction from the original cost-only pilot. No online fitting.
SHARE = 0.6060281538290931

def admit(primaries, owner, session, fraction=SHARE):
    """primaries is a mapping from each available host to (forecast, primary IDs).
    Return membership in the leading floor(fraction * N) sessions by risk / occupancy.
    No reservation, dispatch priority or existing standby is changed here.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("invalid fraction")
    if owner not in primaries:
        return False
    risk, ids = primaries[owner]
    if session not in ids:
        return False
    score = risk / len(ids)
    ahead = total = 0
    for hid, (risk, peers) in primaries.items():
        n = len(peers)
        if not n:
            continue
        if not isfinite(risk) or not 0 <= risk <= 1:
            raise ValueError("invalid forecast")
        total += n
        priority = risk / n
        if priority > score or (priority == score and hid < owner):
            ahead += n
        elif hid == owner:
            ahead += sum(i < session for i in peers)
    return ahead < floor(fraction * total)

def blocked(generated, step, budget):
    """Only valid for an idle, live copy, in this epoch, without partial repair."""
    if generated < 0 or step <= 0 or budget < 0 or not all(map(isfinite,(generated,step,budget))):
        raise ValueError("invalid extension cost")
    return generated * step > budget

def controller(base, *, release, fraction=SHARE):
    """Adapter for DwellServe's ordinary load-first Keep engine, full extensions only."""
    class Policy(base):
        def price(self, s, end):
            cost = super().price(s, end)
            if s.sb is not None or cost == inf or s.host is None:
                return cost
            hosts = {h.id: (self.p(h), h.prim) for h in self.live.values()
                     if h.present and not h.leaving and h.prim}
            return cost if admit(hosts, s.host, s.id, fraction) else inf

        def optimise(self):
            if release:
                for s in self.active.values():
                    if (s.sb is None or s.sb_busy or s.host not in self.live
                        or self.H[s.host].leaving or s.state not in ('gen', 'think')
                        or s.rec is not None or s.ready is not None):
                        continue
                    gap = sum(max(0, min(end,s.ctx)-max(start,s.sb_len))
                              for start,end in self.spans.get(s.id, ()))
                    if blocked(gap, self.rate, self.threshold):
                        if self.scoring():
                            self.effort.update(released=1, released_slots=self.H[s.sb].sb[s.id])
                        self.drop_sb(s)
            return super().optimise()
    return Policy
