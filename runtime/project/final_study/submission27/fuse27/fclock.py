"""Physical mixed-step reservation. A paid fragment requires a live decode boundary.
Any issued work is billed up front; stalled, preempted or discarded grants never refund.
The original job dispatcher handles all standalone tasks and foreground preemption."""
from lean import *
from pathlib import Path
R=Path(__file__).resolve().parent
M=124
def read(name):return json.loads((R/name).read_bytes())
@lru_cache(1)
def calibration():
    micro=read('micro.json');jobs=read('gpu2.json')
    assert len(micro)==6 and len(jobs)==42 and all(r[2]==0 for r in read('attn.json'))
    assert all(not err and ok is not False for row in micro for runs in row['checks'].values() for err,ok in runs)
    samples=defaultdict(list)
    for row in micro+jobs:
        if row['b']>2:continue
        t=row['times']
        for size in [60,124]:
            samples[size,row['p']].append(median(t[str(size)][3:])-median(t['0'][3:]))
    curves={}
    for size in (60,124):
        vals=sorted((p,max(v))for (m,p),v in samples.items()if m==size)
        # Monotone, upper observed median over both tested foreground lengths and batch sizes.
        high=0.;curves[size]=[]
        for p,t in vals:
            high=max(high,t)
            curves[size].append((p,high))
    return curves
@lru_cache(None)
def increment(p,m=M):
    t=calibration()[m]
    for i in range(1,len(t)):
        if p<=t[i][0]:break
    (l,a),(r,b)=t[i-1:i+1]
    # Include 5% timing margin, and charge a full message even for the final partial block.
    return 1.05*(a+(b-a)*(p-l)/(r-l))+quote(m)*8/1e8
@lru_cache(None)
def fee(u,p,m=M):
    return sum(increment(i,m)for i in range(u,p,m))
def fused(parent,billing):
    class Base(parent):
        def attach_group(self):
            super().attach_group()
            self.offering=None;self.booked={};self.scheduled={};self.paused={}
            self.standalone=0;self.paid_mixed=0;self.marginal=0;self.uid=0
        def price(self,s,end):
            if self.offering is None:return super().price(s,end)
            key,e,amount,b=self.offering
            assert key==s.id and end==e and self.author==s.id
            return amount if self.fits(math.ceil(1.e6*amount),self.seal['id_wire']+b) else math.inf
        def charge(self,s,end):
            if self.offering is not None:
                # Fully debited by Chain.commit, including the launch overhead.
                return 0.
            return super().charge(s,end)
        def purchase(self,s,h,p,mode):
            lo=s.sb_len;g=self.gpu_us
            gross=tariff(lo,p);tag=mode>0
            nominal=fee(lo,p,mode) if tag else gross
            bill=max(gross,nominal) if billing=='gross' else nominal
            if not tag:
                ok=self.commit(s,h,p)
                if ok:
                    self.standalone+=self.gpu_us-g
                    self.seal['solo_us']+=self.gpu_us-g
                return ok
            wire=math.ceil((p-lo)/mode)*quote(mode)
            if not self.fits(math.ceil(bill*1.e6),self.seal['id_wire']+wire):return False
            old_wire=self.seal['id_wire']
            self.offering=(s.id,p,bill,wire)
            try:
                # The generic ledger computes the stand-alone part and then the
                # remainder. The whole mixed fee belongs in the second part.
                with patch.object(self.g,'t_pre',lambda n,p=0:0.):
                    ok=self.commit(s,h,p)
            finally:self.offering=None
            if not ok:return False
            self.seal['id_wire']=old_wire+wire
            assert self.gpu_us-g==math.ceil(bill*1e6)
            j=self.op[s.id]
            assert j.kind=='sb' and j in h.q and j.n==p-lo
            self.booked[j.seq]=(mode,p)
            self.paid_mixed+=self.gpu_us-g
            self.standalone+=math.ceil(gross*1.e6)
            self.marginal+=nominal
            self.seal['purchases']+=1;self.seal['planned']+=p-lo
            self.kick(h)
            return True
        def residents(self,h):
            return [self.S[i]for i in h.prim if self.S[i].state=='gen' and self.S[i].host==h.id]
        def choose_job(self,h):
            return min(h.q,key=lambda j:(j.kind!='call' and j.kind=='sb',j.dl,j.seq))
        def kick(self,h):
            if self.offering is not None:return
            if h.run is not None or h.gone or not h.q:return super().kick(h)
            j=self.choose_job(h)
            if j.kind!='sb' or j.seq not in self.booked:return super().kick(h)
            if not 1<=h.ngen<=2:return
            if self.scheduled.get(h.id):return
            here=self.residents(h)
            if len(here)!=h.ngen:return
            wakes=[]
            for s in here:
                if s.id not in self.steps:continue
                step=self.steps[s.id]
                elapsed=(self.now-s.gen_start)/step
                when=s.gen_start+max(1,math.ceil(elapsed-1e-7))*step
                wakes.append((max(self.now,when),s.id,s.k,s.epoch,step))
            if not wakes:return
            rec=min(wakes);self.scheduled[h.id]=rec
            self.push(rec[0]+1e-9,'fuse',h.id,rec)
        def on_fuse(self,hid,rec):
            h=self.H[hid]
            if self.scheduled.pop(hid,None)!=rec:return
            if h.gone or h.run or not h.q:return
            j=self.choose_job(h)
            if j.seq not in self.booked:return self.kick(h)
            _,i,k,ep,step=rec
            s=self.S[i]
            if s.host!=hid or s.k!=k or s.epoch!=ep or s.state!='gen' or h.ngen>2:return self.kick(h)
            residents=self.residents(h)
            assert h.ngen==len(residents) and 1<=h.ngen<=2
            assert abs((self.now-s.gen_start)/step-round((self.now-s.gen_start)/step))<1e-5
            m,target=self.booked[j.seq];left=j.p0+j.done;count=min(m,j.n-j.done)
            assert left+count<=target<=12000 and j.sid in h.sb and target+EXTRA<=h.sb[j.sid]
            assert h.sb[j.sid]>=left+m
            dt=increment(left,m)
            # Delay every active generation. The anchor has completed a step at this
            # boundary. The next grant cannot begin until the whole anchor step ends.
            for u in residents:
                assert self.paused.get(u.id,(0,))[0]<self.now+1e-8
                self.paused[u.id]=(self.now+dt,u.k,u.epoch)
                u.gen_start+=dt;u.gen_end+=dt
            h.q.remove(j);h.run=j;h.busy_until=self.now+step+dt
            self.push(h.busy_until,'chunk',hid,(j,count))
            self.gpu_sb+=dt
            self.seal['actual_extra']+=dt
            self.seal['mixed_wall']+=step+dt
            self.seal['served']+=count;self.seal['grants']+=1
            self.seal['front_pause']+=dt*h.ngen
        def on_gend(self,i,ep):
            s=self.S[i]
            if s.state=='gen' and ep==s.epoch and self.now<s.gen_end-1e-8:
                self.push(s.gen_end,'gend',i,ep)
                return
            h=s.host
            r=super().on_gend(i,ep)
            if h in self.live and self.H[h].q:self.kick(self.H[h])
            return r
        def start_gen(self,s):
            r=super().start_gen(s)
            if s.host in self.live and self.H[s.host].q:self.kick(self.H[s.host])
            return r
        def session_lost(self,s,h):
            # During a pause retain all output committed before the step.
            until,k,ep=self.paused.get(s.id,(0,None,None))
            if s.state=='gen' and s.k==k and ep==s.epoch and until>self.now:
                s.gen_start-=until-self.now;s.gen_end-=until-self.now
            return super().session_lost(s,h)
        def summary(self,*args):
            assert self.gpu_us==self.paid_mixed+self.seal['solo_us']
            assert self.seal['actual_extra']<=self.marginal+1e-6 and self.seal['served']<=self.seal['planned']
            assert self.seal['front_pause']<=2*self.seal['actual_extra']+1e-6
            self.seal.update(standalone_eq=self.standalone,mixed_us=self.paid_mixed,quoted=self.marginal)
            return super().summary(*args)
    return Base
