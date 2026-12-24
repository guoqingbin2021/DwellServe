"""Offline schedules for a feasibility certificate. The real departure and future turns are privileged."""
from elastic import fits,FULL,TURN,EXTRA
from profile_cost import mixed
from math import inf
def oracle(parent,arm):
    placement=arm in ('placement','joint','jointdepth','spread','consolidate')
    future=arm not in ('online','placement')
    depth=arm in ('depth','jointdepth')
    class Perfect(parent):
        def attach_group(self):
            super().attach_group()
            if future:self.early=True
            self.extra_issued=0
            self.thin_issued=0
            self.attr={}
        def choose_live(self,s,exclude,stay):
            if not placement:return super().choose_live(s,exclude,stay)
            x=s.calls[s.k][0];target=x+TURN+EXTRA
            dt=self.W['slo']-(self.now-s.t0 if stay is None else 0.)
            options=[]
            for h in self.live.values():
                here=h.id==stay
                if not h.present or h.leaving or h.id in exclude or s.id in h.sb:continue
                n=len(h.prim)-int(here)
                if not here and (n>=2 or any(i in self.growth for i in h.prim)):continue
                if not fits(h,s.id,target):continue
                lag=self.queue(h)+(mixed(x) if h.ngen else self.g.t_replay(x))
                if s.id==self.overtaking and lag>dt:continue
                score=(n,-h.dep,lag)
                if arm=='spread':score=(n,lag)
                if arm=='consolidate':score=(-h.dep,n,lag)
                options.append(((lag>dt,*score,not here,h.id),h))
            return min(options,key=lambda x:x[0])[1] if options else None
        def until_reset(self,s,ctx):
            # Forecast service until completion or the next genuine reset. Future workload
            # lengths are allowed in the offline construction only, never in work claims.
            if s.state=='queued':
                t=self.now+self.g.t_replay(s.calls[s.k][0],s.ctx)+s.calls[s.k][1]*self.g.t_dec(2,ctx)
            elif s.state=='gen':t=s.gen_end
            else:t=self.now
            if s.state!='think':ctx+=s.calls[s.k][1]
            for a,o,gap,reset,*_ in s.calls[s.k+1:]:
                if reset:break
                t+=gap+self.g.t_replay(a,ctx)+self.g.t_dec(2,ctx+a)*o
                ctx+=a+o
            return t
        def prepare(self,s,source,end):
            if s.sb_busy or s.rec is not None or s.ready is not None or s.xfer is not None:return
            if source.leaving or source.gone or s.host!=source.id or end<=s.sb_len or end<=0:return
            if source.dep>self.until_reset(s,end):return
            if s.sb is not None and (s.sb not in self.live or self.H[s.sb].dep<=source.dep):self.drop_sb(s)
            mem,work,credit=self.inputs()
            new=s.sb is None
            if (new and not credit) or mem<=0 or work<=0:return
            saved=s.ctx
            try:
                s.ctx=end
                want=end
                if depth:
                    # Only leave a non-serial input suffix unpaid if it is estimated
                    # to fit and a full stream cannot currently be afforded.
                    if end-s.sb_len+512*int(new)>mem or self.price(s,end)>work:
                        remain=self.W['slo']-max(self.delays)
                        for x,n,serial in reversed(list(self.edges(s,s.sb_len,end))):
                            if serial or mixed(n,x)>remain:break
                            remain-=mixed(n,x);want=x
                        if want<=s.sb_len:return
                cost=self.price(s,want);amt=want-s.sb_len+512*int(new)
                if cost>work or amt>mem:return
                choices=[]
                for h in self.live.values() if new else (self.H[s.sb],):
                    if h.id==source.id or not h.present or h.leaving or h.gone or h.dep<=source.dep or s.id in h.prim:continue
                    if self.free(h,False)<amt or len(h.prim)>2:continue
                    target=min(FULL,end+TURN+EXTRA) if s.state!='think'else FULL
                    shared=any(self.S[i].host==source.id for i in h.sb)
                    choices.append(((not fits(h,s.id,target),shared,h.ngen,self.queue(h),-self.free(h,False),-h.dep,h.id),h))
                if not choices:return
                h=min(choices,key=lambda x:x[0])[1]
                if self.commit(s,h,want):
                    self.extra_issued+=1;self.thin_issued+=int(want<end)
            finally:s.ctx=saved
        def enqueue(self,h,j):
            ans=super().enqueue(h,j)
            if future and j.kind=='call':
                s=self.S[j.sid]
                if s.state=='queued' and s.host==h.id and j.p0==s.ctx:
                    self.prepare(s,h,s.ctx+j.n)
            return ans
        def optimise(self):
            if not future:return super().optimise()
            for s in sorted((s for s in self.active.values() if self.available(s)),key=lambda x:(self.H[x.host].dep,x.ctx,x.id)):
                if self.available(s):self.prepare(s,self.H[s.host],s.ctx)
        def session_lost(self,s,h):
            if self.scoring():
                self.attr[h.id,s.id]=dict(id=s.id,call=s.k,kind=s.state,arrival=s.call_t if s.state=='queued'else None,
                    start=s.gen_start if s.state=='gen'else None,ctx=s.ctx,sb=s.sb_len,depart=h.dep,
                    credits=self.credit_n,workers=len(self.live),links=self.hops)
            return super().session_lost(s,h)
        def summary(self,*args):
            z=super().summary(*args)
            log=[]
            for e in z['exits_detail']:
                v=[]
                for r in e['loss']:
                    ix=e['host'],r['sid']
                    t=self.attr[ix].copy()
                    assert t['kind']==r['at_loss'] and abs(t['depart']-e['t'])<1e-6
                    t.update({k:r[k]for k in ('within','ttft','stall','hold','ready','promoted')})
                    if t['kind']=='gen':
                        g=self.cad_records[ix]
                        t.update(n=g['n'],ack=g['acked'],slack=g['slack'])
                    v.append(t)
                log.append(dict(host=e['host'],time=e['t'],loss=v))
            z['for_bound']=log
            z['oracle_preparations']=[self.extra_issued,self.thin_issued]
            return z
    return Perfect
