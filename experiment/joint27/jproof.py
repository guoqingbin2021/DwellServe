import jbase,jfront,jpair,jkeep,jlearn,jfair,jbalance,ftrack,fcontrol
from jfront import *
DEPS=list(dict.fromkeys(x for m in (jbase,jfront,jpair,jkeep,jlearn,jfair,jbalance)
    for x in [*m.DEPS,m.__name__+'.py']))
def select(j,a,pred):
    src,place,billing=a.split('_')
    if src in ('menu','solid','price','shortest','complete'):return jbase.build(j,a,pred)
    if src=='both':return jfront.build(j,a,pred)
    if src=='slack':return jpair.build(j,a,pred)
    if src=='keep':return jkeep.build(j,a,pred)
    if src in ('fair','min','lock'):return jfair.build(j,a,pred)
    if src in ('alone','admit','demand'):return jlearn.build(j,a,pred)
    if src in ('simple','cover','pair'):return jbalance.build(j,a,pred)
    if src in ('lease','track'):return ftrack.build(j,a,pred)
    if src in ('jointmenu','jointsolid'):
        # Same placement, common foreground, only the depth controller changes.
        return jkeep.join(jfront.protect(fcontrol.build(j,src[5:]+'_load_'+billing,pred),'both'),'keep')
    raise KeyError(src)
def build(j,a,pred):
    class Probe(select(j,a,pred)):
        def attach_group(self):
            super().attach_group();self.highmarks=Counter();self.audit_ledger=[];self.sampled_jobs={}
        def kick(self,h):
            paid=self.seal['held_s'];count=self.seal['suspends']
            before=h.ngen
            live=[(u,u.gen_start,u.gen_end,self.calls[self.index[u.id,u.k]][4]) for u in self.residents(h)
                  if (u.id,u.k) in self.index] if before==1 and h.q and not h.run else []
            r=super().kick(h)
            if self.seal['suspends']>count:
                assert len(live)==1 and before==h.ngen and h.run.kind=='call'
                u,start,end,stall=live[0]
                delta=self.seal['held_s']-paid
                assert 0<delta and abs(delta-h.busy_until+self.now)<1e-7
                assert abs(u.gen_start-start-delta)<1e-7 and abs(u.gen_end-end-delta)<1e-7
                assert abs(stall+delta-self.calls[self.index[u.id,u.k]][4])<1e-7
                assert self.admission_slack(u)>=-1.e-7
                self.seal['verified_holds']+=1
            return r
        def commit(self,s,h,p):
            old=s.sb_len;prev=self.gpu_us
            b=int((self.now-self.W['t_start'])//30)
            g=self.budget_use.get(b,0.)
            z=super().commit(s,h,p)
            if z:
                coin=self.gpu_us-prev;period=self.budget_use.get(b,0.)-g
                assert coin>=0 and -1e-6<=coin-1e6*period<=1.000001
                assert self.budget_use[b]<=30*self.W['work_frac']*len(self.live)+1e-7
                assert self.gpu_us<=3068456*self.credit_n
                assert self.mass<=int(self.P['limit']*26000*len(self.live))+1
                self.highmarks[s.id]=max(self.highmarks[s.id],p)
                self.seal['checked_prepaid']+=coin
                self.seal['checked_commits']+=1
            return z
        def issue_call(self,s):
            # Reset is public only once the next input is issued.
            if s.calls[s.k][3]:self.highmarks[s.id]=0
            return super().issue_call(s)
        def on_fuse(self,hid,rec):
            h=self.H[hid];old=self.seal['grants']
            r=super().on_fuse(hid,rec)
            if self.seal['grants']>old:
                j=h.run
                assert j.seq in self.booked and j.sid in h.sb and j.p0+j.done<j.p0+j.n
                self.sampled_jobs[hid]=j.seq,j.done,h.busy_until
            return r
        def on_chunk(self,hid,arg):
            j,c=arg;h=self.H[hid]
            if j.kind=='sb' and j.seq in getattr(self,'booked',{}) and not h.gone and h.run is j:
                seq,done,when=self.sampled_jobs.pop(hid)
                assert (seq,done)==(j.seq,j.done) and abs(self.now-when)<1.e-7
                assert 0<c<=self.booked[seq][0]
                self.seal['checked_chunks']+=1
            return super().on_chunk(hid,arg)
        def session_lost(self,s,h):
            if self.scoring() and s.state=='gen':
                p=self.highmarks[s.id]
                assert s.sb_len<=p
                self.audit_ledger.append((s.id,s.k,h.id,p,s.sb_len,self.drops.get(s.id,'none') if hasattr(self,'drops') else '-'))
            return super().session_lost(s,h)
        def summary(self,*args):
            assert self.seal['checked_prepaid']==self.gpu_us and self.seal['suspends']==self.seal['verified_holds']
            z=super().summary(*args);z['causes']=self.audit_ledger;return z
    return Probe
