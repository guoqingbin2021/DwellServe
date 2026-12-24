"""Independent paired tasks. Each (site, group, profile, workload) has one policy-free input digest."""
import os,sys,json,hashlib,csv,datetime,time,random,functools,collections,math,gc
for name in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import numpy as np
import engine as S
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
DEFAULT_W = dict(
    think_med=30.0, agent_think_med=60.0, tool_med=3.0, agent_tasks=25, agent_sys=2000,
    agent_ctx_cap=12000, agent_summary=2000, bud_chat=3500, tool_lo=150, tool_hi=900, agent_frac=0.5,
    notice_max=30.0, notice_zero=0.3, hazard_user=True, uplink_mbps=100.0, slo=1.0,
    kappa=0.5, eps_load=0.01, pen_const=2.0, bf=0.05,
    beta_pre=0.15, beta_dec=0.3,
    sb_horizon=900.0, sb_chunk=256, sb_max_gen=2, sb_headroom=0.2, sb_reserve_k=1.0, sb_min_value=0.02, sb_per_tick=40, tick=30.0,
    t_start=7 * 3600.0, t_arr0=7.5 * 3600.0, t_arr1=19.5 * 3600.0, t_end=21 * 3600.0,
    m0=8 * 3600.0, m1=20 * 3600.0, load=1.0, garages=6, cap_tokens=26000,
    gpu_profile="gpu_profile.json")   # results/<file> from measure_gpu.py; e.g. gpu_profile_a40_qwen3-8b.json


def metrics(sim, W):
    rec = [c for c in sim.calls if W["m0"] <= c[0] < W["m1"]]
    d = np.array([c[2] + c[4] for c in rec])
    aff = np.array([c[3] for c in rec], bool)
    slo = W["slo"]


    hours = (W["m1"] - W["m0"]) / 3600
    fleet=sim.fleet_area
    assert fleet>0 and len(rec)>0
    exact=sum(max(0.,min(h.dep,W["m1"])-max(h.arr,W["m0"])) for h in sim.H)
    assert abs(exact-fleet)<1e-4
    assert 0<=sim.standby_area+sim.primary_area<=fleet*sim.g.cap+1e-4
    sess_bad, sess_all = {}, set()
    for c, dd in zip(rec, d):
        sess_all.add(c[5])
        if c[3] and dd > slo:
            sess_bad[c[5]] = 1
    dep_viol = int(np.sum(aff & (d > slo)))
    oth_viol = int(np.sum(~aff & (d > slo)))
    return dict(
        seen=len(sess_all),bad=len(sess_bad),calls=len(rec), slo_viol=float(np.mean(d > slo)), disrupted=float(np.mean(aff & (d > slo))),
        affected=float(np.mean(aff)), sess_disrupted=len(sess_bad) / max(1, len(sess_all)),
        dep_viol_per_k=1000.0 * dep_viol / len(rec), other_viol_per_k=1000.0 * oth_viol / len(rec),
        p99_aff=float(np.percentile(d[aff], 99)) if aff.sum() >=100 else None,
        p50=float(np.percentile(d, 50)), p99=float(np.percentile(d, 99)), p999=float(np.percentile(d, 99.9)),
        mean=float(d.mean()), mean_aff_delay=float(d[aff].mean()) if aff.any() else None,
        goodput_per_h=float(np.sum(d <= slo) / hours),
        hits=sim.hits, hit_protected=sim.hit_prot, forced=sim.forced,
        gpu_recovery_s=sim.gpu_rec, gpu_standby_s=sim.gpu_sb, net_gb=sim.net_bytes / 1e9,
        fleet_gpu_s=fleet, overhead_frac=sim.gpu_sb / max(1.0, fleet),
        mem_util=sim.primary_area/(fleet*sim.g.cap),standby_mem=sim.standby_area/(fleet*sim.g.cap),
        p95=float(np.percentile(d,95)),n_affected=int(aff.sum()),scans=sim.scans,scan_cpu_s=sim.scan_cpu,
        created=sim.created,syncs=sim.syncs,at_commit=sim.new_commit,refresh_commit=sim.refreshed_commit,
        deferred=sim.deferred,work_rejected=sim.work_rejected,goodput_gpu_h=float(np.sum(d<=slo)*3600/fleet),
        admit_wait=len(sim.admit_q))



@functools.lru_cache(None)
def days(site):
 train=[];test=collections.defaultdict(list)
 for r in csv.DictReader(open('datasets/'+site+'.csv')):
  d=r['day']
  if datetime.date.fromisoformat(d).weekday()>4:continue
  a,e=int(r['start']),int(r['end']);u=r['group']
  if d<'2019-07-01':train.append((a,e-a,u))
  elif d<'2020-01-01':test[d].append((a,e,u))
 return train,test
@functools.lru_cache(None)
def history(site,user):return S.DwellModel(days(site)[0],user)
def schedule(site,split,i):
 train,test=days(site)
 old=json.load(open('datasets/pilot.json')) if site=='palo' else sorted(test)[:26]
 remaining=sorted(set(test)-set(old))
 if split=='pilot':
  rng=np.random.default_rng(1000+i)
  keys=rng.choice(sorted(test),6,replace=False).tolist()
 elif split=='dev':keys=sorted(old)[i*5:i*5+5]
 else:keys=np.random.default_rng(777).permutation(remaining)[i*6:i*6+6].tolist()
 assert len(keys)==(5 if split=='dev' else 6)
 return [(g,a*60.,e*60.,a,u) for g,d in enumerate(keys) for a,e,u in test[d]],keys
@functools.lru_cache(None)
def load(name):
 return json.loads(Path('datasets/'+name+'.json').read_bytes())
@functools.lru_cache(None)
def bank(name,dev):
 return [cs for h,cs in load(name) if (int(h,16)%5==0)==dev]
def calls(rng,typ,w,training=False):
 if typ=='chat' or w['trace']=='legacy':return S.make_session(rng,load('chat'),typ,w)
 b=bank(w['trace'],training or w['split']=='dev')
 src=b[int(rng.integers(len(b)))];out=[];ctx=0
 for k,(x,o) in enumerate(src):
  gap=S.lognorm(rng,w['tool_med'],.7,.5,120) if k else 0.
  cap=w['agent_ctx_cap']
  o=min(o,cap//4)
  reset=ctx+x+o>cap and k>0
  if reset:ctx=0;x+=w['agent_summary']
  x=min(x,cap-o)
  out.append((x,o,gap,reset,k>0));ctx+=x+o
 return out
@functools.lru_cache(12)
def lifetimes(trace,ctx,tool,profile,slow):
 w=dict(DEFAULT_W,trace=trace,split='dev',agent_ctx_cap=ctx,tool_med=tool)
 if trace=='legacy':return S.session_duration_table(np.random.default_rng(5),load('chat'),w)
 gpu=S.GPU('datasets/'+profile+'.json',26000)
 rng=np.random.default_rng(5)
 out={}
 for typ in ('chat','agent'):
  ds=[]
  for _ in range(1600):
   c=calls(rng,typ,w,True);ds.append(sum(gap+slow*(o*gpu.t_dec(1,4096)+gpu.t_replay(x)) for x,o,gap,*_ in c))
  out[typ]=np.sort(ds)
 return out
def execute(job):
 tag,policy,i,opt=job
 start=time.perf_counter();gc.collect()
 w=dict(DEFAULT_W,split='eval',site='palo',trace='legacy',profile='legacy',slow=1.,lam_per_host=.0008)
 w.update(opt)
 hosts,keys=schedule(w['site'],w['split'],i)
 seed=i+(0 if w['trace']=='legacy' else (3000 if w['split']=='dev' else 5000))
 import random
 random.seed(seed);np.random.seed(seed)
 gpu=S.GPU('datasets/'+w['profile']+'.json',w['cap_tokens'])
 gpu.a=[x*w['slow'] for x in gpu.a];gpu.b=[x*w['slow'] for x in gpu.b]
 pol=S.POLICIES[policy].copy()
 if w.get("budgeted") and policy in ("Simple-20","Simple-25","Simple-10"):
  pol["commit_sync"]=True
 dw=history(w['site'],pol['hazard_user'])
 table=lifetimes(w['trace'],w['agent_ctx_cap'],w['tool_med'],w['profile'],w['slow'])
 sim=S.Sim(gpu,hosts,dw,None,table,pol,w,seed)
 rate=w['load']*w['lam_per_host']
 rng=np.random.default_rng(2000+seed);cid=0;t=w['t_arr0']
 bucket=-1;digest=hashlib.sha256(str((hosts,[h.ntc for h in sim.H])).encode())
 while t<w['t_arr1']:
  if int(t//300)!=bucket:
   bucket=int(t//300);pres=max(1,sum(a<=bucket*300<e for _,a,e,_,_ in hosts))
  t+=rng.exponential(1/(rate*pres))
  if w['trace']!='legacy' and t>w['t_arr1']:break
  typ='agent' if rng.random()<w['agent_frac'] else 'chat'
  c=calls(rng,typ,w)
  if not c:continue
  digest.update(str((t,typ,c)).encode())
  sim.S[cid]=S.Sess(cid,typ,c,t);sim.push(t,'sarr',cid);cid+=1
 sim.run(w['t_end'])
 m=metrics(sim,w)
 started={s.id for s in sim.S.values() if w['m0']<=s.t0<w['m1']}
 waits=[sim.wait[s] for s in started if s in sim.wait]
 rec=[c for c in sim.calls if w['m0']<=c[0]<w['m1']]
 cens=[s for s in started if sim.S[s].state!='done']
 overdue={r[5] for r in rec if r[2]+r[4]>w['slo']}
 assert len(sim.index)==len(sim.calls)<=len(sim.demands)
 pending=[(s,k) for s,k in sim.demands-sim.index.keys() if w['m0']<=sim.S[s].call_t<w['m1']]
 m.update(unserved_or_late=len((overdue&started)|set(cens)),no_first_token=len(set(s for s,k in pending)),elapsed_h=(w['m1']-w['m0'])/3600)
 total=m['standby_mem']+m['mem_util']
 m.update(tag=tag,policy=policy,group=i,seed=seed,days=keys,opt=opt,input=digest.hexdigest(),hosts=len(hosts),sessions=cid,
          primary=m['mem_util'],mem_util=total,offered=len(started),delayed=sum(d>1e-8 for d in waits),notadmitted=len(started)-len(waits),
          wait_p99=float(np.quantile(waits,.99)) if waits else None,wait_sum=sum(waits),unfinished=len(cens),pending=len(pending),
          all_bad=len(overdue),all_rate=len(overdue)/max(1,m['seen']),conservative=len((overdue&started)|set(cens))/max(1,len(started)),
          checks=sim.checks,peak=sim.peak,cap=gpu.cap,ov=0,evicted=sim.evictions,refused=sim.refused,promoted=sim.prom,partial=sim.partial,
          wall=time.perf_counter()-start)
 return m
