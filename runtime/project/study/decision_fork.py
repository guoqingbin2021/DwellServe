"""Pair an optional repair with NO repair at exactly the same pre-action state.
All labels and counterfactual outcomes are collected after the policy has acted."""
from resident_route import *
from resident_reserve import Reserve
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json,hashlib,random,gzip,time,os,sys
from functools import lru_cache
import pandas as pd
import numpy as np
DIR=HERE/'runs'/'decision_fork'
DESIGN="""Development only; no learning and no final tests. Reuse all 24 sample() dates/seeds and the archived base trajectory. Each second after normal scheduling log the first feasible extra split rebuild for each (session, turn, state gen/think). Exactly one predetermined target per proposal, using the same eligibility and order as resident_route_checked. Sample min(48, available) uniformly per schedule using a separate fixed RNG, before any outcome or future exposure filtering. For each sampled proposal run one intervention only from the same initial input and exact pre-decision state, then revert to normal scheduling through drain. Common skipping baseline verified against resident_route_checked. Outcome labels: session-level D and A, changes to the selected and OTHER sessions, exposure, work including packaging and receiver, actual paid bytes, standby area. Every replay is a different possible world. Do not sum potential gains as deployable results. Labels on the complete action catalogue measure opportunity without assuming execution. Features allow only visible budget, static calibration, committed states, causal histories and queue status. No seed/site/day/IDs, labels, future host departure, output length, future request or terminal scores fed to learner. Group by date across sites or independent synthetic seed; no random row split. Counterfactual benefit and side effects required for end-to-end learning. If direct benefits rare, do not promote an uplift model. Trainability of separate precursor tasks assessed independently. No threshold/condition search."""
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stamp(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def savez(p,obj):
    q=p.with_suffix('.partial')
    with gzip.open(q,'wt',encoding='utf8',compresslevel=3) as f:json.dump(obj,f,allow_nan=False,separators=(',',':'))
    q.replace(p)
def readz(p):
    with gzip.open(p,'rt',encoding='utf8') as f:return json.load(f)
def corefile(seed):return DIR/'control'/f'{seed}.json.gz'
def pairfile(seed,i):return DIR/'single'/f'{seed}-{i}.json.gz'
def plan():
    from workload import base
    old=HERE/'runs'/NEW/'plan.json'
    source=json.loads(old.read_bytes())['sources'].copy()
    for f in [old,HERE/'resident_reserve.py',Path(__file__).resolve(),ROOT/'v8_4'/'development.py',ROOT/'v5'/'source_v4'/'engine.py']:
        source[f.relative_to(ROOT).as_posix()]=sha(f)
    assert all(sha(ROOT/k)==v for k,v in source.items())
    jobs=sample()
    cutoff=base.cfg0['risk_history_before']
    assert all(j['phase']=='train' and (j['site']=='synthetic' or j['day']>=cutoff) for j in jobs)
    spec=dict(design=DESIGN,jobs=jobs,sources=source,risk_before=cutoff,n_per_schedule=48,draw_rng_base=771077)
    for name in ('control','single'):(DIR/name).mkdir(exist_ok=True,parents=True)
    path=DIR/'plan.json'
    if not path.exists():
        with path.open('x',encoding='utf8') as f:json.dump(spec,f,indent=2)
    assert json.loads(path.read_bytes())==spec
    return spec

def observe(x,s,h,mem,work,credit,fee,eta,wire,old,amount):
    """Feature boundary. No read of future calls, hidden departure, event heap, job ID or labels."""
    a=x.H[s.host];b=int((x.now-x.W['t_start'])//30)
    log=x.books.get(s.id)
    gen=s.state=='gen'
    current=x.admission_slack(s) if gen else x.W['slo']
    outgoing=max(0.,x.tx.get(s.host,0.)-x.now)
    incoming=max(0.,x.rx.get(h.id,0.)-x.now)
    pos=log.count(x.now) if log is not None else (max(0,int((x.now-s.gen_start)/x.steps[s.id])) if gen and s.id in x.steps else 0)
    seen=log.length if log is not None else 0
    booked=x.obligations(s,b)
    y=dict(generating=int(gen),turn=s.k,context=s.ctx,session_age=x.now-s.t0,
        gen_age=x.now-s.gen_start if gen else 0.,observed_output=pos,live_confirmed=seen,
        slack=current,old_missing=old,old_serial_s=old*x.rate,base_prefix=s.sb_len,
        mem_need=amount,spare_mem=mem,spare_work=work,credits=credit,
        live_reserve_s=booked,work_fee=fee,wire_tokens=wire,build_s=eta,send_queue=outgoing,receive_queue=incoming,
        spare_after=work-booked-fee,window_left=x.W['t_start']+30*(b+1)-x.now,hosts=len(x.live),
        running=len(x.active),live_streams=len(x.books),global_mass=x.mass,
        src_age=x.now-a.arr,dst_age=x.now-h.arr,src_queue=x.queue(a),dst_queue=x.queue(h),
        src_prim=len(a.prim),dst_prim=len(h.prim),src_gen=a.ngen,dst_gen=h.ngen,
        dst_backups=len(h.sb),dst_free=x.free(h,False),src_backups=len(a.sb),
        existing=int(s.sb is not None))
    for prefix,host in [('src',a),('dst',h)]:
        for t in (30,60,300):
            y[f'{prefix}_risk{t}']=x.risk(host,[float(t)])
    y={k:float(v) for k,v in y.items()}
    assert all(np.isfinite(v) for v in y.values())
    return y

class Branch(Repair):
    route_mode='split'
    potential=Reserve.potential
    obligations=Reserve.obligations
    def attach_group(self):
        super().attach_group()
        self.epochs=Counter()
        self.retired={}
        self.seen=set()
        self.proposals=[]
        self.choice=None
        self.when_done=None
        self.promoted_at=None
        self.cancelled_at=None
        self.tagged=None
        self.tested=False
    def issue_call(self,s):
        if s.calls[s.k][3] and s.rec is None and s.ready is None and s.xfer is None:
            self.retired[s.id,self.epochs[s.id]]=self.now
            self.epochs[s.id]+=1
        return super().issue_call(s)
    def on_gend(self,sid,ep):
        super().on_gend(sid,ep)
        if self.S[sid].state=='done':self.retired.setdefault((sid,self.epochs[sid]),self.now)
    def drop_sb(self,s):
        if self.tagged is not None and self.tagged.sid==s.id and self.op.get(s.id) is self.tagged and s.sb is not None and self.cancelled_at is None:
            self.cancelled_at=self.now
        return super().drop_sb(s)
    def on_chunk(self,hid,arg):
        j,k=arg
        if j is self.tagged and self.matches(j) and self.H[hid].run is j and j.done+k==j.n:
            self.when_done=self.now
        return super().on_chunk(hid,arg)
    def optimise(self):
        # Always run the unmodified incumbent. Bypass Repair's blanket extra pass.
        super(Repair,self).optimise()
        if not self.scoring() or self.admit_q or not self.active:return
        if self.intervene is not None and self.now!=self.intervene['time']:return
        mem,work,credit=self.inputs()
        if mem<=0 or work<=0:return
        for s in self.active.values():
            if self.intervene is not None and s.id!=self.intervene['sid']:continue
            identity=(s.id,s.k,s.state)
            if identity in self.seen:continue
            if not self.available(s) or s.kv<s.ctx or s.ctx<256 or self.g.t_replay(s.ctx)<.60*self.W['slo']:continue
            if s.state=='think' and s.ctx>=9000:continue
            fresh=s.sb is None
            amount=s.ctx-s.sb_len+512*int(fresh)
            if amount>mem or (fresh and not credit):continue
            m=sum(max(0,v-max(u,s.sb_len)) for u,v in self.spans.get(s.id,()))
            if m*self.rate<=self.threshold:continue
            path,fee,eta,wire=self.repair_route(s)
            if fee>work:continue
            hosts=self.live.values() if fresh else [self.H[s.sb]]
            good=(h for h in hosts if h.present and not h.leaving and h.id!=s.host and
                  self.free(h,True)>=self.bud(s,s.ctx+512) and self.free(h,False)>=amount and
                  (self.site!='synthetic' or self.H[s.host].gar!=h.gar))
            h=min(good,key=lambda h:(h.ngen,len(h.prim),len(h.sb),self.queue(h),self.risk(h,[30.]),h.id),default=None)
            if h is None:continue
            self.seen.add(identity)
            features=observe(self,s,h,mem,work,credit,fee,eta,wire,m,amount)
            entry=dict(time=self.now,sid=s.id,k=s.k,epoch=self.epochs[s.id],origin=s.host,dest=h.id,features=features)
            if self.intervene is None:
                self.proposals.append(entry)
            else:
                assert self.choice is None and entry==self.intervene,(self.now,s.id,entry,self.intervene)
                self.choice=entry
                self.offer=(s.id,fee,path)
                try:assert self.commit(s,h,s.ctx)
                finally:self.offer=None
                self.tagged=self.op[s.id]
                self.c['repair_issued']+=1
                break
    def summary(self,*a):
        result=super().summary(*a)
        badA=set();badD=set();affected=set();late=set()
        for (sid,k),idx in self.index.items():
            t,_,p,aff,stall,_=self.calls[idx]
            if not self.W['m0']<=t<self.W['m1']:continue
            if aff:affected.add(sid)
            if p+stall>self.W['slo']:
                badA.add(sid);late.add((sid,k))
                if aff:badD.add(sid)
        assert len(badD)==result['D'] and len(badA)==result['A']
        result['ids']=dict(A=sorted(badA),D=sorted(badD),exposed=sorted(affected),late=sorted(late))
        result['area']=self.standby_area
        if self.intervene is None:
            lab=[]
            for r in self.proposals:
                t=r['time'];sid=r['sid'];old=self.H[r['origin']];target=self.H[r['dest']]
                retire=self.retired.get((sid,r['epoch']))
                assert retire is not None and retire>=t and old.dep>t and target.dep>t
                end=min(retire,old.dep,target.dep)
                delay=r['features']['build_s']
                lab.append(dict(active_s=retire-t,owner_s=old.dep-t,receiver_s=target.dep-t,
                    life_s=end-t,room=int(end-t>=delay),owner_first=int(old.dep<min(target.dep,retire)),
                    reachable_exposure=int(t+delay<=old.dep<min(retire,target.dep)),
                    owner_late=int(sid in badD)))
            result['catalog']=self.proposals;result['labels']=lab
        else:
            assert self.choice==self.intervene and self.tagged is not None and result['repair_issued']==1
            sid=self.choice['sid']
            result['action']=dict(done=self.when_done,cancelled=self.cancelled_at)
        return result
def simulate(j,pack,entry=None):
    class Model(Branch):
        intervene=entry
        append_fee=append_cost()
    return runone(j,pack,'base.full',Model)
KEYS=('digest','N','D','A','loss','within','exposed_exits','onsite','H','R','total_work_h','charged_network_gb','mean_mem','plan_hash','dispatch_hash','place_hash','timing_digest','delay_p99')
def ctrl(j):
    seed=j['seed'];p=corefile(seed)
    if p.exists():return seed
    ref=readz(HERE/'runs'/NEW/f'{seed}.json.gz')[0]
    assert ref['arm']=='base'
    v=simulate(j,clean_inputs(j))
    for k in (*KEYS,'exits_detail'):
        assert v[k]==ref[k],(seed,k)
    ids=list(range(len(v['catalog'])))
    rng=random.Random(771077+seed)
    sample_ids=sorted(rng.sample(ids,min(48,len(ids))))
    savez(p,dict(job=j,base={k:v[k] for k in (*KEYS,'area','ids')},x=v['catalog'],y=v['labels'],draw=sample_ids))
    return seed
@lru_cache(1)
def packed(seed):
    j=next(j for j in sample() if j['seed']==seed)
    return j,clean_inputs(j),readz(corefile(seed))
def single(item):
    seed,i=item;p=pairfile(seed,i)
    if p.exists():return
    j,pack,o=packed(seed)
    b=o['base'];r=o['x'][i];sid=r['sid']
    v=simulate(j,pack,r)
    assert v['digest']==b['digest'] and v['timing_digest']==b['timing_digest'] and v['N']==b['N']
    out=dict(seed=seed,index=i,signature=stamp(r),label=v['action'])
    for k in ('A','D','loss','within','H','R','total_work_h','charged_network_gb','area','delay_p99'):
        out[k]=v[k]-b[k]
    for k in ('A','D','exposed','late'):
        base=set(map(tuple,b['ids'][k])) if k=='late' else set(b['ids'][k])
        alt=set(v['ids'][k])
        out['saved_'+k]=len(base-alt);out['new_'+k]=len(alt-base)
        if k in ('D','A'):
            assert out['new_'+k]-out['saved_'+k]==out[k]
            out['own_'+k]=int(sid in alt)-int(sid in base)
            out['others_'+k]=out[k]-out['own_'+k]
    out['build_network_gb']=v['repair_network_gb']
    out['direct_completion']=v['repair_finished']
    out['end_hash']=stamp([v[k] for k in ('place_hash','plan_hash','dispatch_hash','D','A')])
    savez(p,out)
def batch(items,fn,workers):
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(fn,it) for it in items]),1):
            f.result()
            if i%24==0 or i==len(items):print('done',i,'/',len(items),'wall',round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
    s=plan()
    if 'controls' in sys.argv:batch(s['jobs'],ctrl,16)
    if 'pairs' in sys.argv:
        pairs=[(j['seed'],i)for j in s['jobs'] for i in readz(corefile(j['seed']))['draw'] if not pairfile(j['seed'],i).exists()]
        batch(pairs,single,24)
