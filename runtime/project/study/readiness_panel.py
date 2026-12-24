"""Precommit engineer-only local replication. No test-phase tasks and no cloud access."""
import defer_cover as algo
from batch_contract import d,lab,ROOT
import qualification as q
from pathlib import Path
import sys, json, re, datetime
DEST=ROOT/'replication'
PLAN=DEST/'plan.json'
ARMS=['risk_guard','risk_full','risk_need','risk_cold','risk_fuse','off_full','load_full','off_guard','load_guard',
      'risk_both','risk_quiet','risk_base','risk_stop','risk_defer','off_base','off_both']
ENDPOINTS=[['risk_guard','risk_full','gpu_h'],['risk_guard','risk_cold','D'],['risk_both','risk_base','charged_network_gb']]
NOTE="""Engineering replication only. Preflight on fit jobs found completed calls in the measurement window are an outcome, so do not assert equal completed counts. Assert identical complete input and notice digests and session count. Not a paper holdout. Lock the simple risk_guard for ID-only replay and risk_both for strict replay before any new scores. Compare within their contracts, keep all negative outcomes. No rerank, no reuse for model fitting. Same 8B, 1 second, 20% reserve, 12% work, 100Mbps two hops, same generator, offsets and notice draws. Select all first 24 nonadjacent JPL weekdays in the original qualification draw order absent, together with adjacent dates, from any previously recorded study plan. Caltech has no remaining dates and Palo fewer than two, so neither qualifies as a multi-date replication. New 24 regular and 24 shifted synthetic seeds. No novel trace source or task bank. Re-use train tasks only. All decisions logged before scoring. Six directional engineering checks, two panels by three outcomes. Form simultaneous two-sided 95% family percentile intervals Bonferroni 6, fixed 50000 paired cluster resamples within each panel by day/seed stratified on synthetic shift, seed 338073. Expected directions strictly negative. D and A per 10000 sessions, GPU hours and network GB per 10000, exit rate per exposed exit. Guard vs full D and A, strict vs base D and A, p99, GPU, memory, exit rates, placement interactions and all other contrasts descriptive, no noninferiority claim. A clear regression precludes rollout of that arm. Passing supports a bounded cross-host mechanism probe subject to hardware correctness, not proof of leadership or deployment. Failing an endpoint retains negative evidence; no replacement picked using these dates. No final training, submission run or purchase."""
def spec():
    files=sorted(p for p in (d.HERE/'runs').rglob('plan.json') if p!=PLAN and DEST not in p.parents and (ROOT not in p.parents or p.parent.name in ('fit','defer','mechanism','device')))
    dates=set()
    seeds=set()
    for p in files:
        s=p.read_text(encoding='utf-8-sig')
        dates.update(re.findall(r'20[12]\d-\d\d-\d\d',s))
        seeds.update(int(k) for k in re.findall(r'"seed"\s*:\s*(\d+)',s))
    choices={};jobs=[]
    for site,days in q.pool().items():
        used=set(dates); selected=[]
        for dt in days:
            near={str(datetime.date.fromisoformat(dt)+datetime.timedelta(days=k))for k in (-1,0,1)}
            if near&used:continue
            used.add(dt);selected.append(dt)
        choices[site]=selected
    assert len(choices['jpl'])>=24 and not choices['caltech'] and len(choices['palo'])<=1
    for i,day in enumerate(choices['jpl'][:24]):
        jobs.append(dict(site='jpl',day=day,seed=8130000+i,phase='train',profile='8B',domain='trace',work_frac=.12))
    for shifted in (False,True):
        for i in range(24):
            seed=8131000+int(shifted)*100+i
            jobs.append(dict(phase='train',day=str(seed),seed=seed,site='synthetic',slots=16,group_size=4,
                shift=shifted,domain='shift'if shifted else 'regular',profile='8B',work_frac=.12))
    assert len(jobs)==72 and all(j['seed']not in seeds for j in jobs)
    src=sorted(p.name for p in d.HERE.glob('*.py')if not p.name.startswith(('contract_probe','contract_report','contract_check','cloud_guard','contract_figure','contract_pack','probe_')))
    return dict(note=NOTE,jobs=jobs,arms=ARMS,primary=ENDPOINTS,eligible=choices,prior_days=len(dates),
        prior={str(p.relative_to(d.HERE).as_posix()):d.sha(p)for p in files},
        source=d.source_map(src+['results/failover-costs.json','results/host-copy.csv','results/diagnose-summary.csv','results/pending-hardware.csv']))
def verify(plan):
    for origin,key in [(d.HERE,'prior'),(d.ROOT,'source')]:
        for name,h in plan[key].items():assert d.sha(origin/name)==h,name
    assert plan['note']==NOTE and plan['arms']==ARMS and plan['primary']==ENDPOINTS
def run(args):
    j,arms=args
    pack=d.clean_inputs(j)
    key=None
    for a in arms:
        p=DEST/f"{j['seed']}-{a}.json.gz"
        if not p.exists():
            z=d.runone(j,pack,'base.full',algo.controller(a));z['arm']=a
            d.savez(p,z)
        else:z=d.readz(p)
        assert z['N']>0 and 0<=z['D']<=z['A']<=z['N'] and 0<=z['within']<=z['loss']
        assert z['peak']<=26000 and z['mean_mem']<=20.000001
        assert z['held']==z['linked']+z['discarded']
        assert z['network_checks']>=z['counts'].get('stream_packets',0)
        if a.split('_')[1]in ('full','need','guard','fuse','cold','quiet'):assert z['charged_network_gb']==0
        cur=tuple(z[k]for k in ['digest','timing_digest','N'])
        if key is None:key=cur
        assert cur==key,(j,a,key,cur)
if __name__=='__main__':
    if sys.argv[1:] not in (['lock'],['run'],['verify']):raise SystemExit('lock | run | verify')
    if sys.argv[1]=='lock':
        plan=spec()
        DEST.mkdir(exist_ok=True,parents=True)
        if not PLAN.exists():
            with PLAN.open('x')as f:json.dump(plan,f,indent=2)
        assert json.loads(PLAN.read_bytes())==plan
    plan=json.loads(PLAN.read_bytes())
    verify(plan)
    print('locked',d.sha(PLAN),'prior plans',len(plan['prior']),'dates',plan['prior_days'],'jobs',len(plan['jobs']),'arms',len(ARMS),flush=True)
    if sys.argv[1]=='run':d.batch([(j,ARMS)for j in plan['jobs']],run,18)


