"""Measured 8B replay. Optimize a suffix of at most two baseline chunks."""
from path_dp import Table,solve,path_edges
from scheduler import require
from functools import lru_cache
table=Table()

@lru_cache(maxsize=65536)
def path(p,n):
    require(n>0 and 0<=p and p+n<=12000,"out of profile")
    fixed_count=max(0,(n-1)//1024-1)
    start=p+fixed_count*1024
    base,plan,gap=solve(start,n-1024*fixed_count,table.cost)
    floor=sum(table.cost(*edge)[0] for edge in path_edges(start,base))
    if -gap*50<=floor:plan=base
    steps=(1024,)*fixed_count+tuple(plan)
    lookup={pos-p:size for pos,size in path_edges(p,steps)}
    dt=sum(table.measured(t,pos) for pos,t in path_edges(p,steps))
    require(sum(steps)==n and dt<=sum(table.measured(min(1024,n-k),p+k)for k in range(0,n,1024))+1e-9,"profile regression")
    return dt,lookup,base!=plan

class Balanced:
    def charge(self,s,want):
        require(self.W["sb_chunk"]==1024,"wrong grid")
        return path(s.sb_len,want-s.sb_len)[0]*(1+self.W["beta_pre"])

    def kick(self,h):
        # Delegate the original dispatcher for all foreground work.
        if h.run is not None or not h.q or h.gone or any(j.kind!="sb" for j in h.q):
            return super().kick(h)
        require(self.P["disc"] in ("edf","fifo"),"unknown standby priority")
        if h.ngen>self.W["sb_max_gen"]:return
        j=min(h.q,key=lambda j:(j.dl,j.seq) if self.P["disc"]=="edf" else j.seq)
        _,lookup,changed=path(j.p0,j.n)
        size=lookup[j.done]
        if not j.done:
            self.c["started_plans"]+=1
            self.c["changed_plans"]+=int(changed)
        require(0<size<=min(self.W["sb_chunk"],j.n-j.done),"bad partition")
        dt=self.g.t_pre(size,j.p0+j.done)*(1+self.W["beta_pre"]*(h.ngen>0))
        h.q.remove(j)
        h.run,h.busy_until=j,self.now+dt
        self.gpu_sb+=max(0.,min(h.busy_until,h.dep,self.W["m1"])-max(self.now,self.W["m0"]))
        self.push(h.busy_until,"chunk",h.id,(j,size))
        self.c["balanced_chunks"]+=1

    def sync_sb(self, s):
        from engine import Job
        if s.sb is None or s.sb_busy:
            return
        hb = self.H[s.sb]
        if not hb.present or hb.leaving:
            self.drop_sb(s)
            return
        old=hb.sb.get(s.id,0)
        want=s.ctx
        if self.P.get("trim"):
            want=self.protect(s)
        if want<=s.sb_len:
            if old==0:self.drop_sb(s)
            return
        if not old and not self.credit_available():
            self.deferred+=1;self.drop_sb(s);return
        need=want+512
        if self.free(hb,False)+old<need:
            # keep the completed prefix until a foreground reservation needs its space
            self.refused+=1
            if old==0:self.drop_sb(s)
            return
        if 'limit' in self.P and self.mass+need-old>self.P['limit']*len(self.live)*self.g.cap:
            if old==0:self.drop_sb(s)
            return
        if self.W.get('budgeted'):
            # Common per-30 s pool GPU service cap, debited before enqueue.
            bucket=int((self.now-self.W['t_start'])//30)
            charge=self.charge(s,want)
            if self.budget_use.get(bucket,0)+charge>self.W.get('work_frac',.12)*30*len(self.live):
                if not old:self.drop_sb(s)
                self.work_rejected+=1;return
            self.budget_use[bucket]=self.budget_use.get(bucket,0)+charge
        if not old:
            if self.W.get('budgeted'):self.credit-=1
            self.created+=1
            self.new_commit+=int(not self.ticking)
        else:
            self.syncs+=1
        self.mass+=need-old
        hb.sb[s.id]=need
        self.check(hb)
        s.sb_busy=True
        j=Job(s.id,"sb",want-s.sb_len,s.sb_len,1e18,self.nseq(),s.epoch)
        self.op[s.id]=j
        self.enqueue(hb,j)

