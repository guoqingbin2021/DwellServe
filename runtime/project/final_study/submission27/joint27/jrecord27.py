"""Passive snapshots only. Outcome and standalone replay diagnostics are appended after the last event."""
from collections import Counter
from steady import solo
def observe(base):
    class Probe(base):
        def attach_group(self):
            super().attach_group();self.atissue={};self.atplace=Counter()
        def enqueue(self,h,j):
            if j.kind=='call':
                s=self.S[j.sid]
                if (s.id,s.k) not in self.atissue:
                    self.atissue[s.id,s.k]=(h.ngen, int(h.run is not None and h.run.kind=='sb'),int(h.run is not None and h.run.kind!='sb'),int(s.calls[s.k][3]),h.id)
            return super().enqueue(h,j)
        def summary(self,*a):
            z=super().summary(*a);spent=solo(self);rows={}
            for (i,k),idx in self.index.items():
                t,_,tt,hit,st,_=self.calls[idx]
                if tt+st<=1 or not self.W['m0']<=t<self.W['m1']:continue
                if i in rows and rows[i][0]<=k:continue
                w=self.wait[i] if k==0 else 0.
                ng,sb,other,reset,h=self.atissue.get((i,k),(0,0,0,0,-1))
                typ='solo' if spent[i,k]>1 else 'admit' if w+spent[i,k]>1 else 'fault' if hit else 'sb_running' if sb else 'other_running' if other else 'with_decode' if ng else 'residual'
                rows[i]=[k,typ,round(tt,6),round(st,6),round(w,6),round(spent[i,k],6),ng,sb,other,reset,h]
            z['why']=rows
            return z
    return Probe
