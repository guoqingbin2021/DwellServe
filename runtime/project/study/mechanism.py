"""Paired local placement x depth mechanism study. One locked study, no external services."""
from history_chain import *
from observe import Observe
import workload
import itertools,sys
from statistics import median
from profile_cost import factor
DESIGN={'m05':(5,12,100),'m10':(10,12,100),'m20':(20,12,100),'m30':(30,12,100),
        'w06':(20,6,100),'w18':(20,18,100),'b050':(20,12,50),'b200':(20,12,200)}
ROUTES=['risk','load','bound']
DEPTHS=['full','need']
ARM=[p+'_'+s for p in ROUTES for s in DEPTHS]
PATH=HERE/'runs'/'mechanism'
@lru_cache(None)
def bank():
    # Define a disjoint group by key and assert disjoint length sequences in this study.
    all_tasks=d.load(ROOT/'v5/datasets/agent.json')
    prev=set(k for v in workload.base.cfg0['sections'].values() for k in v['task_keys'])
    fresh=sorted(set(k for k,x in all_tasks)-prev)
    assert len(fresh)==498 and not {fingerprint(x)for k,x in all_tasks if k in prev}&{fingerprint(x)for k,x in all_tasks if k not in prev}
    return fresh
def jobs():
    tasks=[]
    for k,(site,draws) in enumerate(pool().items()):
        assert len(draws)>=30
        for i,day in enumerate(draws[18:30]):
            tasks.append(dict(phase='mechanism',site=site,seed=5870000+k*100+i,day=day,domain='trace',profile='8B',work_frac=.12))
    for shift in [False,True]:
        for i in range(12):
            seed=5871000+100*int(shift)+i
            tasks.append(dict(phase='mechanism',day=str(seed),seed=seed,site='synthetic',slots=16,group_size=4,
                shift=shift,domain='shift'if shift else'regular',profile='8B',work_frac=.12))
    assert len(tasks)==len({j['seed']for j in tasks})==60
    return tasks
@lru_cache(4)
def locked_input(s):
    j=json.loads(s);assert j['phase']=='mechanism'
    info={'task_keys':bank()}
    with patch.dict(workload.base.cfg0['sections'],mechanism=info):
        return clean_inputs(j)
class Mechanism(Chain):
    reset_mode='off'
    strict=True
    early=False
    interval=0
    close_mode='off'
    def __init__(self,*args):
        super().__init__(*args)
        self.P['limit']=self.mem_pct/100
        self.W['work_frac']=self.compute_pct/100
        self.layer_sum=0;self.history_loss=0
    def initial(self,s,need,exclude):
        if self.location=='bound':return super().initial(s,need,exclude)
        h=super(Observe,self).pick_host(s,need,exclude=exclude,mode='match'if self.location=='risk'else'least')
        if h is not None and self.scoring():self.c['cohost']+=int(bool(h.prim))
        return h
    def depth(self,s,h):
        if self.target_mode=='full':return s.ctx
        # Dynamic shortest admissible prefix. Compute a suffix cost by reverse accumulation
        # over original prompt blocks and serial output positions, never over future calls.
        slack=self.W['slo']-self.queue(h)-max(self.delays)
        if s.state=='gen':
            slack-=self.W['slo']-self.admission_slack(s)
            log=self.books.get(s.id)
            if log:
                uncovered=max(1,log.count(self.now)-log.length)
            else:
                step=self.steps.get(s.id)
                uncovered=max(1,int((self.now-s.gen_start)/step))if step else 1
            slack-=uncovered*self.rate*(factor(1,s.ctx)if h.ngen else 1.)
        if slack<=0:return s.ctx
        bill=0.;p=s.ctx
        for at,n,serial in reversed(list(self.edges(s,s.sb_len,s.ctx))):
            if serial:
                step=self.rate*(factor(1,at)if h.ngen else 1.)
                amount=min(n,max(0,int((slack-bill)/step)))
                p-=amount
                if amount<n:return p
                bill+=amount*step
            else:
                dt=mixed(n,at)if h.ngen else self.g.t_pre(n,at)
                if bill+dt>slack:return p
                bill+=dt;p=at
        return p
    def commit(self,s,h,p):
        prior=s.sb_len
        ok=super().commit(s,h,p)
        if ok and self.scoring():
            self.c['blocks_chosen']+=1;self.c['thin_chosen']+=int(p<s.ctx)
            self.c['saved_suffix']+=s.ctx-p
            self.c['billed_prefix']+=p-prior
        return ok
    def summary(self,*args):
        z=super().summary(*args)
        assert z['mean_mem']<=self.mem_pct+1e-7
        z.update(mem=self.mem_pct,work=self.compute_pct,work_frac=self.compute_pct/100,speed=self.speed,
           good_exit=z['onsite']/z['exposed_exits'] if z['exposed_exits']else None)
        return z
def simulate_cell(j,pack,arm,design,cut=None,perturb=False):
    loc,depth=arm.split('_')
    mem,comp,bw=DESIGN[design]
    class Model(Mechanism):
        location=loc
        target_mode=depth
        mem_pct=mem
        compute_pct=comp
        speed=bw
    # Same shared control path, including the same receiver ranking and one-second scan.
    x=runone(j,pack,'base.full',Model,cut,perturb)
    if cut is None:x.update(arm=arm,design=design,location=loc,depth=depth)
    return x
def protocol():
    src=protect_run.lockfiles()
    for f in FILES2+['field_screen.py','journal.py','commit_state.py']+chainfiles+['mechanism.py','runs/qualification/plan.json']+['runs/'+x+'/plan.json'for x in PRIOR]:
        p=HERE/f;src[p.relative_to(ROOT).as_posix()]=digest(p)
    for p in (ROOT/'v8_4/local/plan.json',ROOT/'v5/datasets/agent.json'):
        src[p.relative_to(ROOT).as_posix()]=digest(p)
    return dict(jobs=jobs(),arms=ARM,settings={k:list(v)for k,v in DESIGN.items()},task_keys_digest=fingerprint(bank()),nkeys=len(bank()),
        sources=src,description="""Local mechanism validation, disjoint from task keys in the current study's train and validation. Existing corpus, not an external blind test. New site-date pairs and four-host failure seeds. Candidate bound_need, common Qwen3-8B cost model, one second TTFT + stall, no departure notice, common recovery code and empirical process notification. Factorial axes change only initial placement and depth. Uniform shortest context order with original input block boundaries. No separate primary decision at compaction, no prefill speculation, no learned predictor, no quiet speculation. All charge serial replay on prior generated positions. Confirmed positions incur the charged journal transfer instead of a second forward. Estimated times, not a proof of exact multi-host output equivalence. All arrivals counted once. D affected late, A all late. Primary interaction: (risk - load) need minus (risk - load) full for D and A at 5/10/20/30% memory, 12% work, 100 Mbps. Include the corresponding difference from 5% to 30%. Report both trace and synthetic panels. 30,000 date-cluster/stratified-seed bootstrap, simultaneous max-t 95% bands over these 20 tests. Secondary: placement gaps, contrasts with bound_need, separate one-factor compute or link changes, paired uncertainty per family. A crossover requires opposite simultaneous signs at two measured budgets. Allow no crossover. No post-selection of endpoints. Metrics: present every exit with at least one loss using equal event weights, exposures, tail delay, active pressure, CPU time and resource demands. No cloud operations.""")
def sample_cell(params):
    j,c=params
    f=PATH/c/(str(j['seed'])+'.json.gz')
    pack=locked_input(json.dumps(j,sort_keys=True))
    data=[simulate_cell(j,pack,a,c)for a in ARM]
    assert len({(r['digest'],r['N'],r['timing_digest'],r['exits'])for r in data})==1
    tmp=f.with_suffix('.tmp')
    with gzip.open(tmp,'wt',encoding='utf8')as w:w.write(dump(data))
    tmp.replace(f)
    return c,j['seed']
def freeze():
    path=PATH/'plan.json';cfg=protocol()
    if not path.exists():
        PATH.mkdir(exist_ok=True)
        old={(j.get('site'),j.get('day'))for p in (HERE/'runs').glob('*/plan.json') if p!=path
             for j in json.loads(p.read_bytes()).get('jobs',[]) if isinstance(j,dict)and j.get('domain')=='trace'}
        assert all((j['site'],j['day'])not in old for j in cfg['jobs'])
        for label in DESIGN:(PATH/label).mkdir(exist_ok=True)
        path.write_text(dump(cfg),encoding='utf-8')
    assert json.loads(path.read_bytes())==cfg
    return cfg
def main():
    cfg=freeze()
    todos=[]
    for c in (sys.argv[1:]or list(DESIGN)):
        todo=[(j,c)for j in cfg['jobs'] if not(PATH/c/(str(j['seed'])+'.json.gz')).exists()]
        random.Random(75281).shuffle(todo)
        todos.extend(todo)
    print('LOCK',digest(PATH/'plan.json'),len(todos),flush=True)
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=20)as workers:
        futures=[workers.submit(sample_cell,param)for param in todos]
        for i,result in enumerate(as_completed(futures)):
            print(*result.result(),i+1,len(todos),round(perf_counter()-start,1),flush=True)
if __name__=='__main__':main()
