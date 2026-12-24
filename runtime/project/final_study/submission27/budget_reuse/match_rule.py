"""Equal-count ablations. Existing updates retain the same privileges in every arm."""
from hashlib import sha256
from math import floor,inf
from ds_budget_core import SHARE

def alternative(base,name,seed):
    if name not in ('risk','hash'):raise ValueError(name)
    class Alternative(base):
        def attach_group(self):
            super().attach_group()
            self.rank_keys={}
        def key(self,sid):
            if sid not in self.rank_keys:
                self.rank_keys[sid]=sha256(f'budget27/{seed}/{sid}'.encode()).digest()
            return self.rank_keys[sid]
        def price(self,s,end):
            cost=super().price(s,end)
            if s.sb is not None or cost==inf or s.host is None:return cost
            if name=='hash':
                keys=[(self.key(i),h.id,i)for h in self.live.values() if h.present and not h.leaving for i in h.prim]
            else:
                keys=[]
                for h in self.live.values():
                    if h.present and not h.leaving and h.prim:
                        risk=self.p(h)
                        keys.extend((-risk,h.id,i)for i in h.prim)
            top=sorted(keys)[:floor(SHARE*len(keys))]
            if any((hid,sid)==(s.host,s.id)for _,hid,sid in top):return cost
            return inf
    return Alternative
