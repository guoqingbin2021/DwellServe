"""Aggregate protected and graceful paths. Keep every site-day and transition."""
from post import *
import math,itertools,statistics,hashlib
from load import compute
def late(y):
    return {str(t['id'])for e in y['detail']for t in e['loss']if t['kind']=='gen'and not t['within']}
armmap={'Load':'both_load_marg','Joint':'keep_joint_marg','Load-off':'off_both_load_marg','Joint-off':'off_keep_joint_marg'}
modes=['Bare',*armmap]
def measures(y):
    r=y['row'];e=y['metrics']
    a=y['mask'];b=late(y)
    assert b<=set(a) and all(a[i]&1 for i in b) and set(a)==set(e)
    assert sum(bool(m&1)for m in a.values())==r['A'] and sum(bool(m&2)for m in a.values())==r['D']
    assert sum(bool(m&4)for m in a.values())==r['A_drain'] and len(e)==r['N']
    events=[e['loss']for e in y['detail']if e['loss']]
    gen=[t for el in events for t in el if t['kind']=='gen']
    assert len(gen)==r['gen']and sum(t['within'] for t in gen)==r['gen_ok']
    assert len(events)==r['exposed_exits']and sum(map(len,events))==r['loss']
    assert abs(sum(sum(t['within']for t in el)/len(el) for el in events)-r['onsite'])<1e-6
    assert len(y['why'])==r['A']
    waits,delay,pause,pre,within,num=zip(*e.values())
    assert abs(sum(waits)-r['wait'])<1e-5 and r['turns']==sum(num)
    return dict(**{k:r[k]for k in ['N','E','D','A','A_drain','turns','window_late','solo_late','gen','gen_ok','wait','wait99','wait1','onsite','exposed_exits','mean_mem','peak','gpu_us','loss','within']},
        gen_late_ttft=sum(t['ttft']>1 for t in gen),gen_with_prefix=sum(t['sb']>0 for t in gen),
        gen_stall=sum(t['stall']for t in gen),B=len(b),good=sum(int(e[i][4]and not (a[i]&4))for i in a),done=sum(within),productive_turns=y['timely_turns'],
        intrinsic=sum(bool(m&16)for m in a.values()),first_solo=sum(w[1]=='solo'for w in y['why'].values()),
        sumstall=sum(pause),sumttft=sum(pre),elapsed=sum(delay),queued99=float(np.percentile(delay,99)),
        increment_s=y['used'],wire=y['wire'],grace_s=y['grace_s'],grace_claims=y['grace_claims'],
        days=1,**{k:y['counts'].get(k,0)for k in ['serial_ack','mix_ack']})
def transition(y0,y1):
    s0=y0['mask'];s1=y1['mask'];assert s0.keys()==s1.keys()
    a,b=late(y0),late(y1);t=collections.Counter()
    for i in s0:
        t[int(i in a),int(i in b),s0[i]&1,s1[i]&1,int(bool(s0[i]&4)),int(bool(s1[i]&4))]+=1
    return t
def keymetrics(frame):
    def ratio(n,d,f=1):return np.divide(n*f,d,out=np.full(n.shape,np.nan),where=d!=0)
    N=frame['N']
    m=dict(G=ratio(frame['gen_ok'],frame['gen'],100),T=ratio(frame['onsite'],frame['exposed_exits'],100),
           B10k=ratio(frame['B'],N,1e4),A10k=ratio(frame['A'],N,1e4),D10k=ratio(frame['D'],N,1e4),
           first_solo10k=ratio(frame['first_solo'],N,1e4),gen_stall_s=frame['gen_stall']/N,A_dr10k=ratio(frame['A_drain'],N,1e4),stall_s=frame['sumstall']/N,ttft_s=frame['sumttft']/N,
           total_s=(frame['sumstall']+frame['sumttft'])/N,latency_s=frame['elapsed']/N,goodput=frame['good']/frame['days'],
           timely_calls=frame['productive_turns']/frame['days'],run_s=frame['increment_s']/N,
           traffic_pct=100*frame['wire']/(N*96561068),wait_s=frame['wait']/N)
    return m
def analyse(out,subset=False):
    plan=json.loads((Q/'load_lock.json').read_bytes())
    assert compute(Q/'capacity')==plan
    csv(pd.DataFrame(plan['records']),out/'load.csv')
    dd=[];turn=[];exits=[];causes=[];cause_pairs=[]
    comps=[(m,m+'-off')for m in ['Joint','Load']]+[('Joint','Load')]+[(m,m+'-safe')for m in modes]+[(m+'-safe','Bare-safe')for m in armmap]+[(m,'Bare')for m in armmap]
    for k in plan['selected']:
        files=sorted((Q/'paired').glob(f'*-{k}.gz'))
        if len(files)!=81 and subset:continue
        assert len(files)==81
        for path in files:
            v=read(path);j=v['j'];r=v['runs'];assert v['k']==k
            orig=read(Q/'capacity'/path.name)
            assert orig['j']==j and v['code']==orig['code']==hashlib.sha256((Q/'panel.py').read_bytes()).hexdigest()
            r.update(orig['runs'])
            assert len(r)==10 and len({u['row']['digest'] for u in r.values()})==1
            if k in [4,8]:
                old=read(T/'cost'/f"200-{j['seed']}-{k}-20.gz")['rows']
                for arm,src in armmap.items():
                    for col in ['mask','detail','why']:assert r[arm][col]==old[src][col],(path.name,arm,col)
            meta={a:j[a]for a in ('seed','site','day')};meta['k']=k
            for a,u in r.items():
                rec=measures(u)
                assert rec['increment_s']<=2*rec['N']+1e-6
                dd.append(dict(meta,arm=a,**rec))
                reasons=collections.Counter(t[1]for t in u['why'].values())
                causes.extend(dict(meta,arm=a,first=why,count=n)for why,n in reasons.items())
                if not a.endswith('-safe'):
                    for l in u['detail']:
                        if l['loss']:
                            exits.append(dict(meta,arm=a,host=l['host'],time=l['time'],exposure=len(l['loss']),timely=sum(t['within']for t in l['loss'])))
            for a,b in comps:
                if b==a+'-off':
                    v0=r[b]['why'];v1=r[a]['why']
                    cohort=collections.Counter((v0.get(i,[0,'timely'])[1],v1.get(i,[0,'timely'])[1])for i in r[a]['mask'])
                    for (why0,why1),n in cohort.items():cause_pairs.append(dict(meta,before=b,after=a,old=why0,new=why1,count=n))
                for flags,n in transition(r[b],r[a]).items():turn.append([j['seed'],j['site'],j['day'],k,b,a,*flags,n])
    csv(pd.DataFrame(cause_pairs),out/'first_pairs.csv')
    csv(pd.DataFrame(causes),out/'first.csv')
    daily=pd.DataFrame(dd)
    csv(daily,out/'daily.csv');csv(pd.DataFrame(exits),out/'exits.csv')
    csv(pd.DataFrame(turn,columns='seed site day k before after B0 B1 A0 A1 drain0 drain1 count'.split()),out/'sessions.csv')
    totals=[];intervals=[];m=matrix(37)
    for k,z in daily.groupby('k'):
        metrics={}
        for a,b in z.groupby('arm'):
            assert len(b)==81
            g=b.drop(columns=['k','seed','arm','site']).groupby('day').sum()
            assert len(g)==37
            v=dict(zip(g.columns,(m@g.values).T))
            metrics[a]=keymetrics(v)
            s={col:w[0]for col,w in v.items()if col not in ['mean_mem','wait99','queued99','peak']}
            s.update(k=k,arm=a,mem=b.mean_mem.mean(),peak=b.peak.max(),median_p99=b.wait99.median(),median_completion_p99=b.queued99.median())
            s.update({m:t[0]for m,t in metrics[a].items()})
            for n in ['A','D','A_drain','E','B','sumstall','sumttft','good','gen_ok','gen']:metrics[a][n]=v[n]
            totals.append(s)
        for a,b in comps:
            for metric,u in metrics[a].items():
                delta=u-metrics[b][metric]
                good=delta[1:][np.isfinite(delta[1:])]
                if not len(good):continue
                l,h=np.quantile(good,[.005,.995])
                intervals.append(dict(k=k,arm=a,ref=b,metric=metric,change=delta[0],lo=l,hi=h,draws=len(good)))
    csv(pd.DataFrame(totals),out/'totals.csv')
    csv(pd.DataFrame(intervals),out/'intervals.csv')
    print('checked',len(dd),'policy rows',len(exits),'exits',len(turn),'transition cells')
if __name__=='__main__':
    out=Q/sys.argv[1];out.mkdir(exist_ok=True,parents=True)
    analyse(out,'partial'in sys.argv)
