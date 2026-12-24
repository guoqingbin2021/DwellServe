"""Causal, revocable receiver certificates and deadline-priced incremental log checkpoints."""
from durable import *
from landmarks import scores
from decision import prob5
def policy(j,arm,pred):
    signals,timing,control=arm.split('_')
    old=advanced(j,'soft-turn')
    class Recheck(old):
        def attach_group(self):
            super().attach_group()
            self.intervals={};self.retired={};self.fresh_risk={}
        def p(self,h):
            if signals=='static':return super().p(h)
            key=(h.id,int(self.now//60)*60)
            if key not in pred:return super().p(h)
            if key not in self.fresh_risk:
                a,b,c,e=pred[key]
                self.fresh_risk[key]=prob5(.7*a+.3*(1.-(1.-b)**.25))
            return self.fresh_risk[key]
        def choose_live(self,s,exclude,stay):
            if control!='joint':return super().choose_live(s,exclude,stay)
            x=s.calls[s.k][0];size=x+TURN+EXTRA;options=[]
            dt=self.W['slo']-(self.now-s.t0 if stay is None else 0.)
            from profile_cost import mixed
            for h in self.live.values():
                here=h.id==stay;n=len(h.prim)-int(here)
                if h.leaving or not h.present or h.id in exclude or s.id in h.sb:continue
                if not here and (n>=2 or any(i in self.growth for i in h.prim)):continue
                if not elastic.fits(h,s.id,size):continue
                lag=self.queue(h)+(mixed(x)if h.ngen else self.g.t_replay(x))
                if s.id==self.overtaking and lag>dt:continue
                damage=0.;room=26000-sum(h.prim.values())+h.prim.get(s.id,0)
                for i in h.sb:
                    a=self.S[i]
                    if a.host not in self.live or a.state!='gen':continue
                    need=self.since[i]+TURN+EXTRA
                    if room>=need>room-size:damage+=self.p(self.H[a.host])
                options.append(((lag>dt,n,self.p(h)+damage,lag,not here,h.id),h))
            return min(options,key=lambda t:t[0])[1] if options else None
        def plan(self,s):
            if s.state!='gen' or s.host not in self.live or self.H[s.host].leaving or s.id in self.deferred or s.rec is not None or s.sb_busy:return
            if s.id not in self.steps:return
            elapsed=self.now-s.gen_start
            done=min(TURN,math.ceil(elapsed/self.steps[s.id]))
            end=min(12000,s.ctx+min(TURN,done+128))
            slack=self.admission_slack(s)-max(self.delays)
            if slack<=0:return
            if s.sb is not None and control!='hold':
                # Rebinding is conditional on a concrete replacement and reserved new credit.
                h=self.H[s.sb];bad=not physical(h,s.id,self.since[s.id]+TURN+EXTRA)
                if bad:
                    if self.now-self.intervals.setdefault(s.id,self.now)>2:self.retired[s.id]=self.now
                else:self.intervals.pop(s.id,None)
            if timing=='full':return s.ctx
            l=0;r=s.ctx//128
            def eta(pos):return sum(billed(n,p)*factor(n,p)for p,n,_ in self.edges(s,pos,end))
            while l<r:
                m=(l+r)//2
                if eta(m*128)<=slack:r=m
                else:l=m+1
            if not l:return
            if timing in ('age','blind') and s.sb is None and done<64 and (timing=='blind' or self.p(self.H[s.host])<2*self.threshold_risk):return
            return min(s.ctx//128*128,((128*l+511)//512)*512)
        def rank(self,s,p):
            retain=s.sb is not None and s.id not in self.retired
            src=self.H[s.host]
            rho=1. if timing=='blind' else self.p(src)
            work=billed(p-s.sb_len if retain else p,s.sb_len if retain else 0.)
            return (not retain,-rho/max(.08,work),s.id)
        def propose_log(self,s,p):
            replace=s.id in self.retired and s.sb is not None
            new=s.sb is None or replace;inc=p+512 if new else p-s.sb_len
            if inc<=0:return
            mem,work,credit=self.inputs()
            if replace:mem+=self.H[s.sb].sb[s.id];credit=True
            if (new and not credit)or inc>mem:return
            if new and timing!='blind' and self.p(self.H[s.host])<self.threshold_risk:return
            if replace and self.now-self.track.get(s.id,-99)<5:return
            self.author=s.id
            try:
                if replace:
                    fee=sum(billed(n,u)*max(1+self.W['beta_pre'],factor(n,u)) for u,n,_ in self.edges(s,0,p))
                    if not self.fits(math.ceil(fee*1e6),self.seal['id_wire']+sum(quote(n)for u,n,_ in self.edges(s,0,p))):return
                else:fee=self.price(s,p)
                if fee>work:return
                best=None;target=None;need=self.since[s.id]+TURN+EXTRA
                for r in self.live.values()if new else [self.H[s.sb]]:
                    if r.id==s.host or r.gone or r.leaving or not r.present or s.id in r.prim or len(r.prim)>=3:continue
                    if self.free(r,False)<inc or not physical(r,s.id,need):continue
                    if replace and r.id==s.sb:continue
                    tied=any(self.S[i].host==s.host for i in r.sb if i!=s.id)
                    left=26000-sum(r.prim.values())-need
                    key=(tied,len(r.prim)>=2,not elastic.fits(r,s.id,need),left<1024,self.queue(r)>.05,len(r.sb),-left,r.id)
                    if best is None or key<best:best=key;target=r
                if target:
                    if replace:
                        self.drop_sb(s);self.seal['moved']+=1
                        assert self.price(s,p)<=work+1e-8
                    if self.commit(s,target,p):
                        self.track[s.id]=self.now
                        self.intervals.pop(s.id,None)
                        self.seal['paid']+=1;self.seal['new']+=int(new)
                    else:self.seal['bounced']+=1
            finally:self.author=None
        def optimise(self):
            if not self.active:return
            pool=[self.p(h)for h in self.live.values() if h.prim and not h.leaving]
            self.threshold_risk=sum(pool)/max(1,len(pool))
            self.retired.clear()
            req=[]
            for s in self.active.values():
                n=self.plan(s)
                if n and (n>s.sb_len or s.id in self.retired):req.append((self.rank(s,n),s,n))
            for _,s,p in sorted(req):self.propose_log(s,p)
    return Recheck

def run(t):
    j,k,arms,folder,tag=t
    file=P/folder/f"{j['seed']}-{k}.gz"
    if file.exists():assert d.read(file)['tag']==tag;return
    b,h=d.stage(j,'dev',k)
    pred=scores(j);rows={};ref=None
    with device(b):
        for arm in arms:
            audit={}
            def make():return d.watch(policy(j,arm,pred),audit)
            x,z=d.simulate(j,b,h,'base',arm,ref,make)
            if ref is None:ref=z
            x.update(seal=z['seal'],audit=audit)
            rows[arm]=x
            if folder.startswith('tmp'):
                print(arm,{q:x['row'][q]for q in 'N D A A_drain onsite loss within gpu_us mean_mem'.split()},z['seal'])
    v.emit(file,dict(tag=tag,rows=rows))
def launch(folder,arms,n):
    q=P/folder;q.mkdir(exist_ok=True)
    jobs=[(j,k)for k in [8,4]for j in d.panel()]
    if folder.startswith('tmp'):jobs=jobs[:1]
    path=q/'lock.json'
    v.stable(path,dict(arms=arms,tasks=jobs,sources={f:v.digest(P/f)for f in ['profile.json','fast.py','loan.py','durable.py','sealed.py',Path(__file__).name]}))
    seq=[(j,k,arms,folder,v.digest(path))for j,k in jobs]
    if n==1:
        for a in seq:run(a)
    else:v.pool(run,seq,n)
if __name__=='__main__':launch(sys.argv[1],sys.argv[3:],int(sys.argv[2]))
