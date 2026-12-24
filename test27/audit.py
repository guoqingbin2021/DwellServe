"""Post-freeze comparisons. All days kept. Ratio of sums on paired calendar resamples."""
from pathlib import Path
import numpy as np,pandas as pd,sys,json,gzip,collections,hashlib,argparse
Q=Path(__file__).resolve().parent
S=Q.parent/'scope27';sys.path.insert(0,str(S))
from summarize import detailed,read,sha,P
A={'keep_joint_marg':'Joint','both_load_marg':'Load','risk':'Risk','short_offer':'Short','boundary':'Boundary'}
A.update({'off_'+k:v+'-off' for k,v in list(A.items())[:2]})
def save(d,n):
    d.to_csv(OUT/(n+'.csv'),index=False,float_format='%.12g',lineterminator='\n')
    return d
def unpack(f):
    x=read(P/f);b=read(S/'panel'/f)
    assert b['source']==sha(P/f) and b['code']==sha(S/'switch.py')
    path=Q/'late'/f
    if path.exists():
        z=read(path);assert z['old']==sha(S/'panel'/f) and z['code']==sha(Q/'late.py')
        for a,y in b['off'].items():y['why']=z['why'][a]
    return {a:dict(y,counts=b['counts'][a])for a,y in {**x['rows'],**b['off']}.items() if a in A}
def listdata(check='all'):
    tags=sha(Q/'fresh.py')+sha(Q/'dispatch.py')+sha(S/'switch.py')
    for j,k in json.loads((P/'lock.json').read_bytes())['tasks']:
        f=f"{j['seed']}-{k}-20.gz"
        old=unpack(f);yield 'frozen',0,k,old
        if check=='early':continue
        for w in [120,200]:
            p=Q/'cost'/(str(w)+'-'+f)
            if check=='partial' and not p.exists():continue
            o=read(p);assert o['code']==sha(Q/'dispatch.py') and o['source']==sha(P/f) and o['cap']==w/100
            yield 'capped',w,k,o['rows']
    if check in ('early','caps'):return
    for j,n,_,_,h in json.loads((Q/'inputs/index.json').read_bytes()):
        assert sha(Q/'inputs'/f"{j['seed']}.gz")==h
        for k in [4,6,8]:
            f=Q/'issues'/f"{j['seed']}-{k}-20.gz"
            if check=='partial' and not f.exists():continue
            o=read(f)
            assert o['source']==h and o['code']==tags and set(o['rows'])==set(A)
            yield 'issues',0,k,o['rows']
def gather(check):
    ar=[];ex=[];moves=[]
    for panel,w,k,ys in listdata(check):
        first=next(iter(ys.values()))
        assert len(ys)==(7 if panel=='issues' else 4)
        for a,y in ys.items():
            assert y['row']['timing']==first['row']['timing'] and set(y['mask'])==set(first['mask'])
            if 'why'in y:assert set(y['why'])=={i for i,m in y['mask'].items()if m&1}
            cnt=collections.Counter(y['counts']);ex0=[]
            d=detailed(k,A[a],y,cnt,ex0)
            d.update(panel=panel,cap=w,held_solo=cnt['wait_solo'],held_mix=cnt['wait_mix'])
            assert 0<=d['completed_positions']<=d['ordered']
            if w:assert d['dispatch_s']<=w*d['N']/100+1e-5
            ar.append(d)
            for item in ex0:ex.append(dict(**item,panel=panel,cap=w))
            if A[a] not in ('Joint','Load'):continue
            x=ys['off_'+a]
            c=collections.Counter()
            for i,m in y['mask'].items():
                before=x['mask'][i]
                if bool(before&1)!=bool(m&1):
                    change='new' if m&1 else 'avoided'
                    late=y if m&1 else x
                    label=late['why'][i][1]if 'why'in late else 'unrecorded'
                    c[change,label]+=1
            assert sum(z*(1 if t=='new'else -1) for (t,_),z in c.items())==d['A']-x['row']['A']
            for (t,l),z in c.items():moves.append(dict(panel=panel,cap=w,k=k,policy=A[a],day=d['day'],site=d['site'],seed=d['seed'],direction=t,first_miss=l,n=z))
    save(pd.DataFrame(ex),'exits')
    v=save(pd.DataFrame(moves),'changes')
    save(v.groupby(['panel','cap','k','policy','direction','first_miss'],as_index=False).n.sum(),'change_types')
    return save(pd.DataFrame(ar),'days')
def metrics(x):
    return dict(G=100*x.gen_ok/x.gen,T=100*x.onsite/x.exposed_exits,B10000=1.e4*x.unique_late/x.N,
        A=x.A,D=x.D,A_drain=x.A_drain,Arate=100*x.A/x.N,Drate=100*x.D/x.N,
        ready_pct=100*x.ready/x.gen,promoted_pct=100*x.promoted/x.gen,paid_s=x.gpu_us*1.e-6/x.N,
        MB=x.id_bytes*1.e-6/x.N,run=x.dispatch_s/x.N,done=x.completed_positions/x.N,
        throughput=x.completed_positions/x.dispatch_s,stream=x.stream_s/x.N,gen_ok=x.gen_ok,gen=x.gen)
def report(d,check):
    key=['panel','cap','k','policy'];cols=[c for c in d if c not in key+['seed','day','site','wait99','mean_mem']]
    ds=sorted(d.day.unique());n=len(ds);assert n==37
    ix=np.random.default_rng(92704).integers(n,size=(30000,n))
    w=np.zeros((len(ix)+1,n));np.add.at(w,(np.arange(len(ix))[:,None],ix),1);w[-1]=1
    g=d.groupby(key)[cols].sum()
    stats=g.assign(**metrics(g),mem=d.groupby(key).mean_mem.mean(),median_p99=d.groupby(key).wait99.median())
    stats['headroom']=np.where(stats.index.get_level_values(1)>0,stats.index.get_level_values(1)/100-stats.run,np.nan)
    save(stats.reset_index(),'totals')
    print(stats[['N','gen_ok','gen','G','T','A','D','run','done']].round(3).to_string(),flush=True)
    if check=='partial':return
    assert len(d)==(648 if check=='early' else 648+1296+(1701 if check=='all' else 0))
    out=[];robust=[]
    for (p,c,k),sub in d.groupby(key[:-1]):
        vec={}
        for label,arm in sub.groupby('policy'):
            assert len(arm)==81 and arm.day.nunique()==37 and arm.seed.nunique()==81
            sums=arm.groupby('day')[cols].sum().reindex(ds)
            vals=pd.DataFrame(w@sums.to_numpy(),columns=cols)
            vec[label]=pd.DataFrame(metrics(vals))
        alts=[('Joint','Joint-off'),('Load','Load-off'),('Joint','Load')]
        if p=='issues':alts += [('Joint',v) for v in ['Risk','Short','Boundary']]
        for a,b in alts:
            delta=vec[a]-vec[b]
            for f in delta:
                v=delta[f].to_numpy()
                assert np.isfinite(v).all()
                l,h=np.quantile(v[:-1],[.005,.995])
                out.append(dict(panel=p,cap=c,k=k,arm=a,reference=b,metric=f,delta=v[-1],lo=l,hi=h))
            for site,q in sub.groupby('site'):
                r=q.groupby('policy')[cols].sum()
                m=pd.DataFrame(metrics(r))
                robust.append(dict(panel=p,cap=c,k=k,arm=a,reference=b,site=site,**(m.loc[a]-m.loc[b]).to_dict()))
    save(pd.DataFrame(out),'intervals')
    save(pd.DataFrame(robust),'site_effects')
if __name__=='__main__':
    op=argparse.ArgumentParser();op.add_argument('--out',type=Path,required=True);op.add_argument('--check',default='all',choices=['early','all','partial','caps'])
    opt=op.parse_args();OUT=opt.out;OUT.mkdir(exist_ok=True,parents=True)
    report(gather(opt.check),opt.check)
