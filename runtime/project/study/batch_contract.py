"""Paired development ablation. Fixed IDs, bulk prefill permitted, bit equality not required."""
import decision_fork as d
import joint_local as lab
from live_check import Charged, choose
from online import Online
from notification_replay import Timed
from profile_cost import mixed
from time import perf_counter_ns
from pathlib import Path
import json,sys
ROOT=d.HERE/'runs'/'contract'
ARMS=[p+'_'+b for p in ['off','risk','load'] for b in ['cold','full','need']]
NOTE="""All 17 fit jobs, identical input, budget, notices, batching of every known ID in chunks of up to 1024. No live KV in cold/full/need. Cold builds no standby. Full and need share short-first periodic priority, prompt-commit release and destination order. Need picks shortest block cut estimated to meet residual slack, allows one maximum 512-position output, includes projected coexecution, alert and queued work. May fail later. Off/risk/load vary only the free primary decision at reset. Compare separately with off_base and risk_both strict from live-check. All software development, no evaluation data."""
class Bulk(Charged):
    placement_policy='original'
    strict=False
    enabled=False
    blocking=0.
    horizon=False
    threshold=0.
    mode=''
    def select_size(self,s):return 0
    def begin_copy(self,s):pass
    def price(self,s,p):
        return sum(self.g.t_pre(min(1024,p-a),a) for a in range(s.sb_len,p,1024))*(1+self.W['beta_pre'])
    def snapshot(self,s):return super(Timed,self).snapshot(s)
    def kick(self,h):
        # No serial decoding or serial trailer costs for ID replay. Preserve late EDF demotion.
        if h.run or h.gone or not h.q:return super(Timed,self).kick(h)
        undo=[]
        for job in h.q:
            if job.kind not in ('rec','delta') or job.sid not in self.frozen:continue
            s=self.S[job.sid]
            if s.state=='intr' and s.stall_t+self.admission_slack(s)<self.now:
                undo.append((job,job.dl));job.dl=self.now+2*self.W['slo']
        j=min(h.q,key=lambda x:(x.kind=='sb',x.dl,x.seq))
        try:
            r=super(Timed,self).kick(h)
            if h.run is j and j.kind in ('rec','delta') and self.S[j.sid].state=='intr' and j.done<j.n<=j.done+self.g.chunk:
                self.touched.add(j.sid)
            return r
        finally:
            for job,dl in undo:job.dl=dl
    def depth(self,s,h):
        end=s.ctx
        if self.style_bulk=='full':return end
        slack=self.W['slo']-self.queue(h)-max(self.delays)
        if s.state=='gen':slack+=self.admission_slack(s)-self.W['slo']
        if s.state=='queued':slack-=self.now-s.call_t
        limit=min(self.W['agent_ctx_cap'],end+512)
        unit=mixed if h.ngen else self.g.t_pre
        for p in range(s.sb_len,end,1024):
            need=sum(unit(min(1024,limit-a),a) for a in range(p,limit,1024))
            if need<=slack:return p
        return end
    def optimise(self):
        if self.style_bulk!='cold':return super().optimise()
    def enqueue(self,h,j):
        super(Online,self).enqueue(h,j)
        if self.style_bulk=='cold' or j.kind!='call' or self.admit_q:return
        s=self.S[j.sid]
        if s.sb_busy or s.rec is not None or s.host!=h.id or h.leaving or s.state!='queued':return
        assert j.p0==s.ctx and j.n==s.calls[s.k][0]
        prev=s.ctx;end=prev+j.n
        assert end<=self.W['agent_ctx_cap']
        q=self.now-s.call_t+(mixed(j.n,prev)if h.ngen else self.g.t_replay(j.n,prev))
        if q+min(self.delays)+self.rate>self.W['slo']:return
        mem,work,credit=self.inputs()
        new=s.sb is None
        if new and not credit:return
        t=perf_counter_ns()
        try:
            s.ctx=end
            dest=min((r for r in self.hosts(s,s.sb_len) if self.site!='synthetic'or h.gar!=r.gar),
                    key=lambda r:(r.ngen,len(r.prim),len(r.sb),self.queue(r),self.risk(r,[30.]),r.id),default=None)
            if dest is None:return
            p=self.depth(s,dest)
            if p<=s.sb_len or p-s.sb_len+512*new>min(mem,self.free(dest,False)) or self.price(s,p)>work:return
            if self.commit(s,dest,p):
                self.c['early_issued']+=1;self.c['early_new']+=int(new)
        finally:
            s.ctx=prev
            if self.scoring():self.guard_time.append((perf_counter_ns()-t)*1.e-6)
    def summary(self,*a):
        z=super().summary(*a)
        assert z['charged_network_gb']==0 and not self.c['stream_packets'] and not self.c['older_rec']
        if self.style_bulk=='cold':assert not z['H'] and not z['mean_mem']
        return z
def controller(arm):
    p,b=arm.split('_')
    if b not in ('cold','full','need'):return choose('live-check',arm,None)
    class Model(Bulk):
        reset_mode=p
        style_bulk=b
        append_fee=d.append_cost()
    return Model
def phase(folder,jobs,arms,note,extra=()):
    folder.mkdir(parents=True,exist_ok=True)
    sources=['batch_contract.py','joint_local.py','online.py','live_check.py','decision_fork.py','field.py','notification_replay.py','history_chain.py','continuity_menu.py','stream_frontier.py','handoff_local.py','renewal.py','journal.py','policy_run.py','factor.py','profile_cost.py','results/failover-costs.json',*extra]
    plan=dict(jobs=jobs,arms=arms,note=note,src={s:d.sha(d.HERE/s) for s in sources})
    p=folder/'plan.json'
    if not p.exists():
        with p.open('x')as f:json.dump(plan,f,indent=2)
    assert json.loads(p.read_bytes())==plan
def one(arg):
    j,arm=arg
    p=ROOT/'fit'/f"{j['seed']}-{arm}.json.gz"
    if p.exists():return
    z=lab.compare(j,controller(arm));z['arm']=arm
    d.savez(p,z)
if __name__=='__main__':
    jobs=lab.tasks()
    if 'test'in sys.argv:
        for a in ['risk_full','load_need','off_cold']:
            z=lab.compare(jobs[-1],controller(a));print(a,z['D'],z['A'],z['H'],z['R'],flush=True)
    else:
        phase(ROOT/'fit',jobs,ARMS,NOTE)
        d.batch([(j,a)for j in jobs for a in ARMS],one,18)

