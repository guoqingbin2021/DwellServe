"""Demand-only reclamation. Never hold a primary slot. Keep the original picker if a target fits.
New request only on the committed-input path and only at local shortfall with global headroom."""
from lab import *
from exchange_rule import choose
def build_exchange(parent,actions=None,veto=None):
    class Exchange(parent):
        def attach_group(self):
            super().attach_group()
            self.exchange_ticket=None;self.recorded=[];self.xlog=[]
            self.by_session={};self.encounters={};self.denied_x=0
            assert not self.pair and not self.isolated and self.rescue=='none'
        def drop_sb(self,s):
            self.by_session.pop(s.id,None)
            return super().drop_sb(s)
        def hosts(self,s,p):
            self.exchange_ticket=None
            opts=list(super().hosts(s,p))
            if opts or self.admit_q or s.state!='queued' or s.sb_busy or s.rec is not None:
                yield from opts;return
            # Only fresh, committed calls with unused compute budget can reach this hook.
            assert self.W['agent_ctx_cap']==12000 and self.now>=s.call_t and self.site!='synthetic'
            hp=self.H[s.host]
            amount=p+512-(self.H[s.sb].sb.get(s.id,0)if s.sb is not None else 0)
            assert amount>0
            offers=[]
            for h in ([self.H[s.sb]] if s.sb is not None else self.live.values()):
                if h.id==s.host or h.leaving or not h.present or s.id in h.prim or self.free(h,True)<SLOT:continue
                room=self.free(h,False)
                assert room<amount
                eligible=[]
                for sid,n in h.sb.items():
                    if sid==s.id or sid not in self.active:continue
                    v=self.S[sid]
                    if v.sb_busy or not touch(self,v) or v.sb!=h.id:continue
                    if gap(self,v)*self.rate>self.threshold:eligible.append([sid,n])
                if not eligible:continue
                rank=self.rank_receiver(h,s,hp,amount)
                offers.append([h.id,amount-room,eligible,list(rank)])
            if not offers:return
            sol=choose(offers)
            if actions is not None:
                x=actions[len(self.recorded)]
                assert x==sol;sol=x
            self.recorded.append([offers,sol])
            if sol is None:return
            h=self.H[sol[0]]
            donors=sol[1]
            ticket=[self.now,h.id,s.host,s.id,s.k,p,amount,self.free(h,False),donors,len(self.recorded)-1]
            if veto is not None and ticket==veto:
                self.denied_x+=1;return
            self.exchange_ticket=ticket
            yield h
        def commit(self,s,h,p):
            d=p+512-h.sb.get(s.id,0)
            if self.free(h,False)>=d:return super().commit(s,h,p)
            ticket=self.exchange_ticket
            assert ticket and ticket[:8]==[self.now,h.id,s.host,s.id,s.k,p,d,self.free(h,False)]
            assert s.state=='queued' and s.id not in ticket[8] and not s.sb_busy
            self.exchange_ticket=None
            released=[]
            for sid in ticket[8]:
                a=self.S[sid]
                assert a.sb==h.id and not a.sb_busy and touch(self,a) and sid!=s.id
                n=h.sb[sid];g=gap(self,a)
                assert g*self.rate>self.threshold
                released.append([sid,n,g])
                if self.scoring():self.effort.update(released=1,released_slots=n)
                self.relinquish=sid
                try:self.drop_sb(a)
                finally:self.relinquish=None
            assert self.free(h,False)==ticket[7]+sum(v[1]for v in released)>=d
            assert all(self.free(h,False)-v[1]<d for v in released)
            before=len(self.paid_log)
            ok=super().commit(s,h,p)
            assert ok and s.sb_busy and len(self.paid_log)==before+1 and self.paid_log[-1][6]>=d-ticket[7]
            self.by_session[s.id]=(h.id,len(self.xlog))
            self.xlog.append([ticket,released,before])
            return ok
        def session_lost(self,s,h):
            if self.scoring() and s.id in self.by_session and s.sb==self.by_session[s.id][0]:
                self.encounters[h.id,s.id]=[self.by_session[s.id][1],s.k,s.sb_len,s.state]
            return super().session_lost(s,h)
        def summary(self,*a):
            z=super().summary(*a)
            events=[]
            for e in z['exits_detail']:
                for r in e['loss']:
                    k=(e['host'],r['sid'])
                    if k in self.encounters:
                        i,c,l,state=self.encounters[k]
                        events.append([i,*k,c,l,state,int(r['usable']),int(r['promoted']),int(r['within']),r['fault_t'],r['hold']])
            if veto is not None:assert self.denied_x>=1
            if actions is not None:assert len(actions)==len(self.recorded)
            assert len(events)==len(self.encounters) and not self.admit_q
            z['reuse'].update(offers=self.recorded,exchanges=self.xlog,affected=events)
            return z
    return Exchange
def exchange_model(phase,j,arm):
    assert arm=='exchange'
    return build_exchange(flow(wrap(build(base(j,phase,'spread')('keep'),False,False),'keep')))
def work(c):run_arms(c,exchange_model)
if __name__=='__main__':
    tasks=commit_plan('all',['exchange'],['exchange.py','exchange_rule.py','lab.py'],'Matched load-first, same hardware and service model. No queue deferral. Keep everything unless a ready committed input cannot fit on any allowed receiver without reclaiming at least one blocked copy from another session. Reclaim smallest total capacity strictly necessary using subset DP, full charge and require immediate replacement commitment. T,D,A vs matched keep. Analyze all opportunities and veto each exchange linked to observed loss. No changes to operating point.','exchange')
    pool(work,tasks,19)

