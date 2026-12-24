"""Post-run attribution; read-only replay of locked decisions and development-only repair."""
import collections, gzip, json, sys, random, shutil
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
from workload import HERE,prepare,inject,source_map,digest,base,require
from observe import Observe
from execute import dump
import trials
from analyze import save,OUT
class Probe:
    def __init__(self,*a):
        self.times=collections.Counter()
        self.badges={}
        self.ledger=collections.defaultdict(list)
        super().__init__(*a)
    def initial(self,s,need,exclude):
        # Restrict P only for the repair. No changing the solver or cold dispatch.
        if self.first in ('bound','balance','bound_greedy'):
            options=[h for h in self.live.values() if h.present and not h.leaving and h.id not in exclude and
                 s.id not in h.sb and self.free(h,True)>=need]
            if not options:return None
            minimum=min(len(h.prim) for h in options)
            skipped=set(exclude)|{h.id for h in options if len(h.prim)>minimum}
            result=super(Observe,self).pick_host(s,need,exclude=skipped,mode='guard' if self.first=='balance' else 'joint')
            assert result is not None and len(result.prim)==minimum
        else:result=super().initial(s,need,exclude)
        if result is not None and self.scoring():self.c["cohost"]+=int(bool(result.prim))
        return result
    def kick(self,h):
        old=h.run
        ans=super().kick(h)
        if h.run is not None and h.run is not old and h.run.kind=="call":
            s=self.S[h.run.sid]
            self.times[s.id,s.k,s.epoch]+=h.busy_until-self.now
        return ans
    def log(self,s,aff):
        if not aff:
            x=s.calls[s.k][0]
            solo=self.g.t_replay(x,s.ctx-x)
            busy=self.times[s.id,s.k,s.epoch]
            self.badges[s.id,s.k]=(solo,busy)
        return super().log(s,aff)
    def session_lost(self,s,h):
        spent=0.
        if s.state in ('gen','intr'):
            r=self.calls[self.index[s.id,s.k]]
            spent=r[2]+r[4]+(self.now-s.stall_t if s.state=='intr' else 0.)
        elif s.state=='queued' or s.pend:spent=self.now-s.call_t
        self.ledger[s.id,s.k].append((self.scoring(),spent>self.W['slo']))
        return super().session_lost(s,h)
    def reduce(self,result):
        causes=['solo','compute','wait','already','exposed','drain']
        first={};count=collections.Counter({k:0 for k in causes})
        other=collections.Counter()
        disturbed=set()
        inwindow=set()
        rescue=set()
        allbad=set()
        for key,i in sorted(self.index.items()):
            sid,k=key
            t,_,p,a,stall,_=self.calls[i]
            if p+stall<=self.W['slo']:continue
            allbad.add(sid)
            if not self.W["m0"]<=t<self.W["m1"]:continue
            if a:
                assert key in self.ledger
                disturbed.add(sid)
                events=self.ledger[key]
                if not any(win for win,_ in events):cause='drain'
                else:
                    inwindow.add(sid)
                    cause='already' if events[0][1] else 'exposed'
                    if cause=='exposed':rescue.add(sid)
            else:
                t0,active=self.badges[key]
                assert t0<=active+1e-6 and active<=p+1e-6
                cause='solo' if t0>self.W['slo'] else 'compute' if active>self.W['slo'] else 'wait'
                if cause=='wait':other['later_wait' if k else 'initial_wait']+=1
            count[cause]+=1
            first.setdefault(sid,cause)
        assert len(first)==result['A'] and len(disturbed)==result['D']
        return dict(D_in=len(inwindow),D_not_pre_late=len(rescue),A_all_turns=len(allbad),D_drain_only=len(disturbed-inwindow),
            **{'first_'+k:sum(x==k for x in first.values())for k in causes},**{'calls_'+k:v for k,v in count.items()},
            initial_wait=other['initial_wait'],later_wait=other['later_wait'])

def evaluate(job,pack,arm):
    E,R,g,hosts,dw,dur,w,tasks,signature=pack
    w=dict(w,work_frac=.12)
    constrained=arm in ("balance","bound","bound_greedy")
    mapped=("joint_greedy" if arm=="bound_greedy" else "joint") if constrained else arm
    Parent,pol,first=trials.factory(E,mapped,job,w)
    class Sim(Probe,Observe,Parent):pass
    Sim.first=arm if constrained else first
    Sim.site=job['site']
    sim=Sim(g,hosts,dw,None,dur,dict(pol,limit=.20,on_notice=E.noop),w,job['seed'])
    inject(sim,E,hosts,tasks)
    tic=perf_counter()
    sim.run(w['t_end'])
    result=sim.summary(job,arm,20,12,signature,R,perf_counter()-tic)
    result.update(sim.reduce(result))
    result.pop('exits_detail')
    if not constrained and job['phase_id'] in ("compare","factor"):
        # Require exact reproduction whenever a frozen cell exists.
        ref=HERE/'runs'/job['phase_id']
        grid=json.loads((ref/'plan.json').read_bytes())['grid']
        if [arm,20,12] in grid:
            i=grid.index([arm,20,12])
            with gzip.open(ref/f"{job['seed']}-{i:02d}.json.gz",'rb')as f:before=json.load(f)
            for k in ('digest','place_hash','plan_hash','D','A','H','G','loss','ready1','within','calls'):
                assert before[k]==result[k],(before[k],result[k],k)
            result['reproduced']=1
    return result
def block(arg):
    j,arms=arg
    p=prepare(j)
    return [evaluate(j,p,a) for a in arms]
def proposal():
    days=[]
    for key in ('factor','compare'):
        plan=json.loads((HERE/'runs'/key/'plan.json').read_bytes())
        for job in plan["jobs"]:
            if job['domain']!='trace' and key=='compare':continue
            baseline=['risk_full','load_full','joint','risk','load','joint_greedy']
            more=['balance','bound','bound_greedy','timer','frugal'] if key=='factor' else ['timer','frugal','future','guard','load_need','risk_need']
            days.append((dict(**job,phase_id=key),baseline+more))
    return days
def run(key,tasks,files,notes):
    path=HERE/'runs'/key
    plan=path/'plan.json'
    if not plan.exists():
        path.mkdir(exist_ok=False)
        (path/"source").mkdir()
        for f in files:shutil.copyfile(HERE/f,path/"source"/f)
        plan.write_text(dump(dict(tasks=tasks,sources=source_map(files),notes=notes)),encoding='utf8')
    cfg=json.loads(plan.read_bytes())
    assert cfg['sources']==source_map(files)
    print(key,digest(plan),flush=True)
    todo=[t for t in cfg['tasks'] if not (path/(str(t[0]['seed'])+'.json.gz')).exists()]
    random.Random(77).shuffle(todo)
    with ProcessPoolExecutor(max_workers=16)as pool:
        for k,data in enumerate(pool.map(block,todo)):
            f=path/(str(data[0]['seed'])+'.json.gz')
            with gzip.open(f.with_suffix(".tmp"),'wt',encoding='utf-8')as z:z.write(dump(data))
            f.with_suffix(".tmp").replace(f)
            print(k+1,len(todo),flush=True)
    rows=[]
    for j,arms in cfg['tasks']:
        with gzip.open(path/(str(j['seed'])+'.json.gz'),'rb')as z:batch=json.load(z)
        assert [r['arm'] for r in batch]==arms and len({r['digest']for r in batch})==1
        for r in batch:
            for k,v in r.pop('counts').items():r['cnt_'+k]=v
            rows.append(r)
    save(key+'-rows.csv',rows)
    print("finished",len(rows),sum(r.get("reproduced",0) for r in rows))
FILES=['workload.py','factor.py','trials.py','observe.py','execute.py','diagnose.py','analyze.py']
if __name__=='__main__':
    run("diagnose",proposal(),FILES,"Attribution. Recheck exact plan and placement hashes and endpoints where available. Test occupancy guard on development only.")

