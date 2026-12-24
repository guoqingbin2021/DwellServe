"""Descriptive recomputations from the frozen and historical releases."""
from pathlib import Path
import json,gzip,collections,sys
import pandas as pd,numpy as np
Q=Path(__file__).resolve().parent;H=Q.parent;T=H/'test27'
ARCH=H if (H/'runtime').exists()else H/'freeze27/github'
def read(f):return json.loads(gzip.decompress(f.read_bytes()))
def csv(df,path):
    df.to_csv(path,index=False,lineterminator='\n',float_format='%.12g')
def matrix(n):
    rng=np.random.default_rng(92704);a=rng.integers(0,n,size=(30000,n))
    h=np.zeros((len(a),n),dtype=np.int16)
    np.add.at(h,(np.arange(len(h))[:,None],a),1)
    return np.vstack((np.ones(n,dtype=np.int16),h)).astype(float)
def post(out):
    old=pd.read_csv(ARCH/'legacy/evidence/dev.csv').query("panel=='original' and grid=='m20'")
    data=pd.read_csv(T/'tables/days.csv').query('cap==200')
    rows=[]
    def calc(d,col,a,b,metric,den,coef):
        def by(x):
            v=d[d[col]==x].sort_values(['day','site','seed'])
            return v[['day','site','seed']].reset_index(drop=True),v.groupby('day')[[metric,den]].sum()
        k,p=by(a);z,q=by(b)
        assert k.equals(z)and p.index.equals(q.index)and not k.duplicated().any()
        mat=matrix(len(p))
        def agg(u):
            v=mat@u.values;return coef*v[:,0]/v[:,1]
        delta=agg(p)-agg(q)
        low,high=np.quantile(delta[1:],[.005,.995])
        rows.append(dict(arm=a,ref=b,k=int(d.k.iloc[0])if col=='policy'else 0,metric=metric,denominator=den,scale=coef,
            pairs=len(k),days=len(p),X=p[metric].sum(),Y=q[metric].sum(),Nx=p[den].sum(),Ny=q[den].sum(),difference=delta[0],lo=low,hi=high))
    for m in ('E','D','A'):calc(old,'method','rank.release','spread.release',m,'N',10000)
    for k in (4,8):calc(data[data.k==k],'policy','Joint','Load','gen_ok','gen',100)
    frame=pd.DataFrame(rows);csv(frame,out/'historical.csv')
    print(frame.round(3).to_string(index=False))
    impact=[]
    for f in sorted((T/'cost').glob('200-*-8-20.gz')):
        x=read(f)['rows']
        def flag(a):
            y=x[a]
            late={str(t['id'])for e in y['detail']for t in e['loss']if t['kind']=='gen' and not t['within']}
            return {int(i):int(i in late)+2*(m&1)for i,m in y['mask'].items()}
        a=flag('off_keep_joint_marg');b=flag('keep_joint_marg')
        assert set(a)==set(b)
        for i in a:impact.append((f.stem.split('-')[1],i,a[i]&1,b[i]&1,a[i]>>1,b[i]>>1))
    v=pd.DataFrame(impact,columns='seed session gen_before gen_after A_before A_after'.split())
    assert len(v)==24124 and not v.duplicated(['seed','session']).any()
    cut=v.groupby(list(v.columns[2:]),as_index=False).size()
    csv(cut,out/'turnover.csv')
    csv(v.groupby(['seed']+list(v.columns[2:]),as_index=False).size(),out/'turnover_days.csv')
    print(cut.to_string(index=False))
if __name__=='__main__':
    out=Q/sys.argv[1];out.mkdir(exist_ok=True,parents=True);post(out)
