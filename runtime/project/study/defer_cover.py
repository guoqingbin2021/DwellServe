"""One-shot development ablation of delaying standby work at tool boundaries.
Never read the next call. Accounting includes all later prep and all paid recovery.
"""
import deadline_cover as v
from batch_contract import d,lab,ROOT,phase
from profile_cost import mixed
from continuity_menu import Seat
class Defer(v.Cover):
    def depth(self,s,h):
        # Complete prompt during gen/queued. At a think boundary retain the exact prompt
        # already present if missing output can fit a single congested replay with slack.
        if self.defer and s.state=='think' and s.sb==h.id and s.sb_len<s.ctx:
            a=self.spans[s.id]
            if a and a[-1][0]<=s.sb_len and a[-1][1]==s.ctx:
                q=self.queue(h)
                eta=max(self.delays)+q+mixed(s.ctx-s.sb_len,s.sb_len)
                if eta<=self.W['slo']:
                    if self.scoring():self.c['wait_decisions']+=1
                    return s.sb_len
        return s.ctx
    def fill(self):
        # Seat.fill with the same deadline gate for an existing destination.
        mem,work,credit=self.inputs()
        if mem<=0 or work<=0:return
        used=set()
        for s in sorted((s for s in self.active.values()if self.available(s)and s.ctx>=256 and
                 self.g.t_replay(s.ctx)>=.60*self.W['slo']),key=lambda s:(s.ctx,s.id)):
            new=s.sb is None
            if new and not credit:continue
            p=s.ctx if new else self.depth(s,self.H[s.sb])
            amount=p-s.sb_len+512*new
            if amount>mem or p<=s.sb_len:continue
            price=self.price(s,p)
            if price>work:continue
            src=self.H[s.host]
            ok=(h for h in super(Seat,self).hosts(s,p) if h.id not in used and self.domain(src)!=self.domain(h))
            h=self.receiver(s,src,ok,p+512) if new else next(ok,None)
            if not h:continue
            assert self.commit(s,h,p)
            used.add(h.id);mem-=amount;work-=price;credit-=new
    def receiver(self,s,source,candidates,amount):
        # The event hook tests at minimal depth. A new receiver must fit the full order.
        return super().receiver(s,source,(r for r in candidates if self.free(r,False)>=s.ctx+512),s.ctx+512)
def controller(arm):
    p,q=arm.split('_')
    if q not in ('seat','guard','paired'):return v.controller(arm)
    class Model(Defer):
        reset_mode=p
        style_bulk='full'
        append_fee=d.append_cost()
        pair=q in ('seat','paired')
        defer=q in ('guard','paired')
    return Model
ARMS=[p+'_'+q for p in ['risk','load','off']for q in ['seat','guard','paired']]
NOTE="""Fixed 17-job development only. All full prompt coverage during generation. Gate output-only refresh on remaining recovery cost at a think boundary after retaining the matching prompt. Conservatively sum maximum observed detection delay, destination queue and one co-scheduled replay estimate. Do not assume a next request. Seat chooses destination by free failover slots per origin as previously implemented; paired adds the same gate. Include later charges. Independent results not visible."""
def one(x):
    j,a=x
    p=ROOT/'defer'/f"{j['seed']}-{a}.json.gz"
    if not p.exists():
        z=lab.compare(j,controller(a));z['arm']=a
        d.savez(p,z)
if __name__=='__main__':
    jobs=lab.tasks()
    phase(ROOT/'defer',jobs,ARMS,NOTE,['deadline_cover.py','defer_cover.py'])
    d.batch([(j,a)for j in jobs for a in ARMS],one,18)

