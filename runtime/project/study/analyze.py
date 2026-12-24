"""Audit the locked tasks. All intervals resample complete, paired schedules."""
from workload import HERE,source_map,digest,np,json,collections,require,prepare
import csv, gzip,sys
OUT=HERE/"results"
OUT.mkdir(exist_ok=True)
def save(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
def load(name,rebuild=False):
    folder=HERE/"runs"/name
    plan=json.loads((folder/"plan.json").read_bytes())
    require(source_map(plan['files'])==plan["sources"],"source drift")
    for f in plan['files']:
        require(digest(HERE/f)==digest(folder/"source"/f),"snapshot drift")
    out=[]
    assert len(plan["jobs"])*len(plan["grid"])==len(list(folder.glob("*.json.gz")))
    with gzip.open(OUT/(name+"-exits.csv.gz"),'wt',encoding='utf8',newline='') as fp:
        wr=csv.writer(fp)
        wr.writerow("seed arm mem work t host affected ready1 ontime usable promoted scored p95_ready".split())
        for job in plan["jobs"]:
            by={}
            signature=prepare(job)[-1] if rebuild else None
            for i,key in enumerate(plan["grid"]):
                with gzip.open(folder/f"{job['seed']}-{i:02d}.json.gz",'rt',encoding='utf8') as f:r=json.load(f)
                for k in job:assert r[k]==job[k]
                assert [r[k]for k in ('arm','mem','work')]==key
                if signature is None:signature=r['digest']
                assert r['digest']==signature and r['peak']<=26000 and r['D']<=r['A']<=r['N']
                assert r["mean_mem"]<=r["mem"]+1e-6
                detail=r.pop('exits_detail')
                events=[e for x in detail for e in x["loss"]]
                assert len(events)==r['loss'] and len(detail)==r['exits']
                assert sum(e['within'] for e in events)==r['within']
                r.update(usable=sum(e["usable"] for e in events),scored=sum(e["scored"] for e in events),
                         repeated=len(events)-len({(e['sid'],e['k'])for e in events}))
                for x in detail:
                    z=x["loss"]
                    wr.writerow([r["seed"],*key,x["t"],x["host"],len(z),sum(a["ready"]<=1 for a in z),
                        *[sum(a[k] for a in z) for k in ['within','usable','promoted','scored']],
                        float(np.quantile([a["ready"] for a in z],.95)) if z else ''])
                for k,v in r.pop('counts').items():r['cnt_'+k]=v
                by[tuple(key)]=r
                out.append(r)
            assert len({(r['N'],r['exits']) for r in by.values()})==1
            for p in ('risk','load'):
                if (p+'_full',0,12) in by:
                    a,b=[by[p+'_'+depth,0,12] for depth in ('full','need')]
                    assert a['H']==b['H']==0
                    for k in ('D','A','G','loss','ready1','within','promoted','plan_hash','place_hash','calls','peak','evict','delay_p99'):
                        assert a[k]==b[k],(job,p,k)
    save(name+'-rows.csv',out)
    print(name,len(out),'verified')
    return out

def summary(rows):
    S=lambda k:sum(r.get(k,0)for r in rows)
    b={k:S(k)for k in 'N D A H R loss exits exposed_exits ready1 within usable promoted scored repeated calls'.split()}
    rate=lambda x,y:100*x/y if y else None
    return dict(jobs=len(rows),**b,D10=1e4*S("D")/S('N'),A10=1e4*S('A')/S('N'),loss10=1e4*S('loss')/S('N'),
        ready_pct=rate(S('ready1'),S('loss')),ontime_pct=rate(S('within'),S('loss')),
        equal_exit_pct=rate(S("onsite"),S('exposed_exits')),near_pct=rate(S('cnt_near_cap'),S('cnt_active_ticks')),
        **{k:S(k)/len(rows) for k in ('mean_mem','G','delay_p99','wait_p99','ttft_p99','switch_time_ms','tick_time_ms')},
        **{k:S(k)for k in sorted({k for r in rows for k in r if k.startswith("cnt_")})})
def contrast(rows,name):
    groups=collections.defaultdict(list)
    for r in rows:
        groups[r['domain']].append(r)
        groups[r['site'] if r['domain']=='trace' else r['domain']+str(r['group_size'])].append(r)
    summaries=[];deltas=[]
    for group,block in groups.items():
        by=collections.defaultdict(list)
        for r in sorted(block,key=lambda z:z['seed']):by[r['arm'],r['mem'],r['work']].append(r)
        for (a,m,w),rs in by.items():
            summaries.append(dict(group=group,arm=a,mem=m,work=w,**summary(rs)))
        rs=next(iter(by.values()))
        idx=collections.defaultdict(list)
        for i,r in enumerate(rs):idx[r['site'],r.get('group_size',0)].append(i)
        rng=np.random.default_rng(32121)
        draws=np.concatenate([rng.choice(v,(10000,len(v)))for v in idx.values()],axis=1)
        def series(rs):
            return np.array([[1e4*r['D']/r['N'],1e4*r['A']/r['N'],r['H'],1e4*r['loss']/r['N'],r['G'],r['delay_p99']] for r in rs])
        panel={k:series(v) for k,v in by.items()}
        def row(label,m,w,v):
            # Precompute bootstrap multiplicities so all endpoints use identical draws.
            ci=np.percentile(weights@v,[2.5,97.5],axis=0)
            d=dict(group=group,contrast=label,mem=m,work=w,n=len(v),lower_D=int(sum(v[:,0]<-1e-9)),higher_D=int(sum(v[:,0]>1e-9)))
            for k,mu,low,high in zip(('D10','A10','H','loss10','G','p99'),v.mean(0),*ci.T.T):
                d.update({k:mu,k+"_lo":low,k+"_hi":high})
            deltas.append(d)
        weights=np.column_stack([(draws==i).mean(1)for i in range(len(rs))])
        for m,w in sorted({k[1:]for k in by}):
            arms=[a for a,mm,ww in by if (m,w)==(mm,ww)]
            if 'risk_need' in arms:
                D=lambda t,i=m,j=w:panel['risk_'+t,i,j]-panel['load_'+t,i,j]
                for t in ['full','need']:
                    row('risk-load_'+t,m,w,D(t))
                    if m>0 and ('risk_need',0,w) in by:row('change_from_zero_'+t,m,w,D(t)-D(t,0,w))
                row('interaction',m,w,D('need')-D('full'))
                for a in ('risk','load'):row(a+'_need-full',m,w,panel[a+'_need',m,w]-panel[a+'_full',m,w])
            for a in ['joint','guard','bounded','slot','joint_greedy']:
                if a in arms:
                    for b in arms:
                        if b!=a:row(a+'-'+b,m,w,panel[a,m,w]-panel[b,m,w])
    save(name+'-summary.csv',summaries)
    if deltas:save(name+'-contrasts.csv',deltas)
if __name__=='__main__':
    for name in sys.argv[1:]:
        contrast(load(name,True),name)

