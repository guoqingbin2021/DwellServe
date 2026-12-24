"""Full-extension standby authorization. Only current owners and causal risk forecasts are needed."""
from math import inf, fsum

def eligible(risks, owner):
    """Maximize total expected exit share covered minus fraction of active source hosts.
    Equal scores enter the set. An empty or entirely zero-risk pool authorizes no new logs.
    """
    if owner not in risks:return False
    total=fsum(risks.values())
    return total>0 and len(risks)*risks[owner]>=total

def upper_charge(pieces, solo, step, factor):
    """Worst modeled concurrent prefill/serial cost across the actual execution chunks."""
    total=0.
    for pos,n,output in pieces:
        if output:
            for offset in range(0,n,4):
                total+=step*min(n-offset,4)*max(1.,factor(1,pos+offset))
        else:
            total+=solo(n,pos)*max(1.,factor(n,pos))
    return total

def billed(parent,factor):
    class Conservative(parent):
        def price(self,s,end):
            cost=super().price(s,end)
            if cost==inf:return cost
            return max(cost,upper_charge(self.edges(s,s.sb_len,end),self.g.t_pre,self.rate,factor))
    return Conservative

def select(parent,mode):
    class Decision(parent):
        def price(self,s,end):
            fee=super().price(s,end)
            if fee==inf or s.sb is not None or s.host is None:return fee
            risks={h.id:self.p(h) for h in self.live.values() if h.present and not h.leaving and h.prim}
            if mode=='moment':
                if s.host not in risks or not risks[s.host]*fsum(risks.values())>=fsum(q*q for q in risks.values()):return inf
            elif not eligible(risks,s.host):return inf
            return fee
    return Decision
