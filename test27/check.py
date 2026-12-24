"""Offline verification of all post-freeze experiments. Keep stored results read-only."""
from pathlib import Path
import sys,subprocess,gzip,json,hashlib,os,tempfile,collections
import pandas as pd
Q=Path(__file__).resolve().parent;ROOT=Q.parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(f):return json.loads(f.read_bytes())
def read(f):return json.loads(gzip.decompress(f.read_bytes()))
def audit():
    if not __debug__:raise RuntimeError('Enable assertions')
    base=ROOT if (ROOT/'runtime').is_dir()else ROOT/'freeze27/github'
    if (ROOT/'runtime').is_dir():
        for name,v in load(ROOT/'MANIFEST.json').items():assert sha(ROOT/name)==v,name
    f=base/'runtime/project/final_study/submission27/freeze27'
    original=load(f/'bank.json');bank=load(Q/'bank.json')
    data=load(Q/'data.json')
    flow=load(Q/'sample_flow.json')
    assert len(flow)==256 and [r[0]for r in flow]==[int((i+.5)*18468/256)for i in range(256)]
    assert collections.Counter(r[-1]for r in flow)==dict(kept=77,previous=59,repeat=113,empty=7)
    assert data['selected']==[r[:-1]for r in flow if r[-1]=='kept']
    assert [k for k,_ in bank]==[r[1]for r in data['selected']]
    assert len(bank)==len(set(k for k,_ in bank))==77 and sum(len(c)for _,c in bank)==3453
    assert len({k for k,_ in original+bank})==len(original)+len(bank)==101
    assert not {str(c)for _,c in original}.intersection(str(c)for _,c in bank)
    old={j['seed']:j for j,k in load(base/'evidence/panel/lock.json')['tasks']}
    index=load(Q/'inputs/index.json')
    assert len(old)==len(index)==81
    for j,count,h,b,digest in index:
        seed=j['seed'];prior=seed-7300000
        assert j==dict(old[prior],seed=seed)
        p=Q/'inputs'/f'{seed}.gz';assert sha(p)==digest
        x=read(p);y=read(f/'inputs'/f'{prior}.gz')
        assert len(x.pop('requests'))==count
        y.pop('requests');assert x==y
    for directory,n in [('cost',324),('issues',243),('late',162)]:
        assert len(list((Q/directory).glob('*.gz')))==n
    print('77 additional issues, 81 matched availability and predictor inputs',flush=True)
def call(file,*args):
    subprocess.run([sys.executable,'-B','-X','utf8',str(Q/file),*map(str,args)],cwd=ROOT,check=True)
def run():
    audit()
    with tempfile.TemporaryDirectory()as tmp:
        out=Path(tmp)
        call('audit.py','--out',out)
        call('device.py','--out',out)
        expected=Q/'tables'
        assert {k.name for k in out.glob('*.csv')}=={k.name for k in expected.glob('*.csv')}
        for p in out.glob('*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(p),pd.read_csv(expected/p.name),rtol=1e-8,atol=1e-8,check_dtype=False)
        assert not pd.read_csv(out/'change_types.csv').first_miss.eq('unrecorded').any()
        call('plot.py','--data',out,'--out',out/'graphs')
        print('All post-freeze tables reproduced from evidence.')
if __name__=='__main__':run()
