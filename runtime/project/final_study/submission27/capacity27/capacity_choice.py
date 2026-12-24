from pathlib import Path
import gzip,json,hashlib
import pandas as pd
P=Path(__file__).resolve().parent;dest=P/'results';dest.mkdir(exist_ok=True)
def read(d):return json.loads(gzip.decompress(d.read_bytes()) if d.suffix=='.gz' else d.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def stable(p,z):
    if not p.exists():p.write_text(json.dumps(z,sort_keys=True,indent=2),encoding='utf8')
    assert read(p)==z
def compute():
    q=P/'steady';cfg=read(q/'lock.json');plan=read(P/'protocol.json')
    assert len(cfg['jobs'])==350 and len(cfg['panel'])==36
    for k,h in cfg['sources'].items():assert sha(P/k)==h
    rows=[];ncheck=0
    for j in cfg['jobs']:
        f=q/(str(j['seed'])+'.gz');d=read(f)
        assert d['tag']==sha(q/'lock.json') and d['job']==j
        old=P/'probe'/f.name
        if old.exists():
            assert read(old)['rows']==d['rows']
            ncheck+=1
        prev=set();assert [u['k'] for u in d['rows']]==plan['loads']
        for x in d['rows']:
            k=x['k'];idx=x['idx'];assert prev.issubset(idx);prev=set(idx)
            if k==8:assert x['digest']==d['digest']
            for label in ('floor','ceil'):
                r=x[label]
                assert r['completed']==r['N']==len(idx) and r['peak']<=26000 and r['at_risk']<=r['late']
                rows.append(dict(seed=j['seed'],day=j['day'],site=j['site'],k=k,fleet=label,mean=d['mean'],digest=x['digest'],**r))
    assert len(rows)==4200 and ncheck==3
    df=pd.DataFrame(rows);df.to_csv(dest/'steady_days.csv',index=False)
    def table(g):
        z=g[['N','turns','wait','wait1','wait0','solo_late','late','at_risk','A_drain','completed']].sum()
        z['waited_pct']=100*z.wait1/z.N;z['extra_pct']=100*z.at_risk/z.turns
        z['all_mean_wait']=z.wait/z.N;z['A_pct']=100*z.A_drain/z.N;z['late_pct']=100*z.late/z.turns
        z['passes']=(z.waited_pct<=5)&(z.extra_pct<=2)&(z.completed==z.N)
        return z
    z=table(df.groupby(['fleet','k']));z.to_csv(dest/'steady.csv')
    table(df.groupby(['site','fleet','k'])).to_csv(dest/'steady_sites.csv')
    print(z['N turns waited_pct extra_pct all_mean_wait late_pct A_pct passes'.split()].round(3).to_string())
    def chosen(fleet):
        p=0
        for k in plan['loads']:
            if not z.loc[(fleet,k),'passes']:break
            p=k
        return p
    result=dict(selected=chosen('floor'),sensitivity=chosen('ceil'),run=chosen('floor')or 1,lock=sha(q/'lock.json'),data=sha(dest/'steady_days.csv'))
    stable(P/'choice.json',result);print(result)
if __name__=='__main__':compute()
