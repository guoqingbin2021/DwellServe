"""Causal support monitoring, never reads planned departures or job labels."""
from math import exp
from design import history
from market import Market


class Monitored(Market):
    def __init__(self,*a):
        self.outside=False
        self.events_seen=set()
        self.expired_domains=0
        super().__init__(*a)

    def on_hdep(self,hid,arg):
        h=self.H[hid]
        unit=60 if self.site=="synthetic" else 3600
        key=(h.gar,self.now)
        if key not in self.events_seen:
            self.events_seen.add(key)
            row=history(self.site).get(int(h.arr//unit),())
            # Previous batches are the only calibration set. Report a change if
            # an unseen 30s neighbourhood is hit; tied failures count just once.
            if not row or not any(abs(t-self.now)<=30 for t in row):
                self.outside=True
                self.c["unexpected"]+=1
        return super().on_hdep(hid,arg)

    def forecast(self,h,t):
        risk=super().forecast(h,t)
        if self.outside and "switch" in self.variant or "flat" in self.variant:
            return 1.-exp(-t/400.)
        if "smooth" in self.variant:
            return (risk*16+1.-exp(-t/400.))/17
        return risk

    def match(self,h,life,load):
        if self.outside and "place" in self.variant:
            return load
        return super().match(h,life,load)

