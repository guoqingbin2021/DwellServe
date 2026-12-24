"""Development repair for the serial history cost. Retain acknowledged generated spans across input holes."""
from mechanism import *
class Retain(Mechanism):
    mode=''
    def attach_group(self):
        super().attach_group()
        self.sparse={}
    def drop_sb(self,s):
        if s.sb is not None:self.sparse.pop(s.id,None)
        return super().drop_sb(s)
    def issue_call(self,s):
        if s.calls[s.k][3]and s.rec is None and s.ready is None and s.xfer is None:
            self.sparse.pop(s.id,None)
        return super().issue_call(s)
    def session_lost(self,s,h):
        q=self.sparse.get(s.id)
        if q and q[0]==h.id:self.sparse.pop(s.id)
        return super().session_lost(s,h)
    def resume_gen(self,s):
        self.sparse.pop(s.id,None)
        return super().resume_gen(s)
    def on_gend(self,sid,ep):
        s=self.S[sid];log=self.books.get(sid)
        if 'i'in self.mode and s.epoch==ep and s.state=='gen'and log and self.valid(sid,log) and log.length and s.sb_len<s.ctx:
            h=self.H[s.sb];n=log.length
            if self.mass+n<=self.P['limit']*len(self.live)*self.g.cap and self.free(h,False)>=n:
                # Store the detached positions in addition to the full 512-position live log reservation.
                if sid in self.sparse and self.sparse[sid][0]!=h.id:self.sparse.pop(sid)
                b,spans=self.sparse.setdefault(sid,(h.id,[]))
                assert b==h.id and (not spans or spans[-1][1]<=s.ctx)
                assert log.prompt==s.ctx and log.length<s.gen_o
                spans.append((s.ctx,s.ctx+n))
                h.sb[sid]+=n;self.mass+=n;self.check(h)
                if self.scoring():self.c['stored_tail']+=n
        super().on_gend(sid,ep)
        if s.state=='done':self.sparse.pop(sid,None)
    def pieces(self,s,lo,hi,receiver):
        b,spans=self.sparse.get(s.id,(-1,()))
        for at,n,output in self.edges(s,lo,hi):
            if not output or b!=receiver:
                yield at,n,int(output)
                continue
            end=at+n
            for x,y in spans:
                if y<=at or x>=end:continue
                if x>at:yield at,x-at,1;at=x
                take=min(y,end)-at
                assert take>0
                yield at,take,2;at+=take
                if at==end:break
            if at<end:yield at,end-at,1
    def bill_older(self,s,p):
        # The archived KV is already on this GPU. Charge a conservative local append
        # fee per contiguous extent using the slowest pinned-to-GPU 512-position trial.
        fee=0.
        for at,n,kind in self.pieces(s,s.sb_len,p,s.sb):
            fee+=self.append_fee if kind==2 else n*self.rate if kind==1 else self.g.t_pre(n,at)
        return fee*(1+self.W['beta_pre'])
    def kick(self,h):
        if h.run or not h.q or h.gone or not self.sparse:return super().kick(h)
        def priority(j):
            dl=j.dl
            if j.kind in ('rec','delta')and j.sid in self.frozen:
                s=self.S[j.sid]
                if s.state=='intr'and s.stall_t+self.admission_slack(s)<self.now:dl=self.now+2*self.W['slo']
            return j.kind=='sb',dl,j.seq
        j=min(h.q,key=priority)
        if j.kind not in ('sb','rec','delta') or j.sid not in self.sparse:return super().kick(h)
        s=self.S[j.sid];lo=j.p0+j.done;hi=j.p0+j.n
        if j.kind!='sb' and s.state=='intr'and j.sid in self.frozen:hi=min(hi,self.frozen[j.sid][0])
        if hi<=lo:return super().kick(h)
        at,n,kind=next(self.pieces(s,lo,hi,h.id));assert at==lo
        if kind!=2:return super().kick(h)
        assert n<=512
        old=self.g.t_pre;block=self.g.chunk;reserve=self.W['sb_chunk']
        self.g.chunk=self.W['sb_chunk']=n
        def append(num,pos):
            assert n==num and pos==lo
            return self.append_fee
        self.g.t_pre=append
        try:r=super(Chain,self).kick(h)
        finally:self.g.t_pre=old;self.g.chunk=block;self.W['sb_chunk']=reserve
        if h.run is j and self.scoring():self.c['attached_'+j.kind]+=n
        return r
    def start_gen(self,s):
        if s.sb is None:self.sparse.pop(s.id,None)
        if 'z'in self.mode and s.sb is None and not self.admit_q and self.select_size(s):
            mem,work,credit=self.inputs();hp=self.H[s.host]
            if mem>=512 and work>=profile()[4]and credit:
                targets=(h for h in self.hosts(s,0)if self.site!='synthetic'or h.gar!=hp.gar)
                h=min(targets,key=lambda v:(v.ngen,len(v.prim),len(v.sb),self.queue(v),self.risk(v,[30.]),v.id),default=None)
                if h is not None:
                    assert s.sb_len==0 and s.id not in h.sb and self.free(h,False)>=512
                    h.sb[s.id]=512;self.mass+=512;self.credit-=1;self.created+=1
                    self.new_commit+=int(not self.ticking);s.sb=h.id;self.check(h)
                    self.c['zero_starts']+=1
        return super().start_gen(s)
    def summary(self,*a):
        assert not self.sparse
        r=super().summary(*a)
        r.update(detached=self.c['stored_tail'],reattached=sum(self.c['attached_'+k]for k in ('sb','rec','delta')),
                 empty_starts=self.c['zero_starts'])
        return r
@lru_cache(1)
def append_cost():
    import csv
    with (OUT/'host-copy.csv').open(encoding='utf-8-sig')as f:
        return .001*max(float(r['up'])for r in csv.DictReader(f)if int(r['q'])==512)
def rescue(j,pack,a,measured=True,cut=None,perturb=False):
    loc,flags=a.split('~')
    class Model(Retain):
        mode=flags
        early='e'in flags
        location=loc
        target_mode='full'
        mem_pct=20
        compute_pct=12
        speed=100
        append_fee=append_cost()
    x=runone(j,pack,'base.full',Model,cut,perturb)
    if cut is None:x.update(arm=a,location=loc)
    return x
protect_run.simulate=rescue
IFILES=chainfiles+['mechanism.py','islands.py','results/host-copy.csv']
if __name__=='__main__':
    study('islands_fit',sample(),['bound~'+x for x in ('-','e','i','zi','ezi','ez')],
       'Exploratory. Same 20/12/100. Keep contiguous input and physically separate, valid positions only. z means allocate the 512 log before building the first input, i denotes detached-history retention on the same receiver GPU, e means early prefill. An eviction deletes both parts.',IFILES)
