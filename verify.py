"""Offline audit of the release. Invoke with Python 3.12 and assertions enabled."""
import sys,json,hashlib,tempfile
from pathlib import Path
import pandas as pd
import analyze
ROOT=Path(__file__).resolve().parent
S=ROOT/'runtime/project/final_study/submission27'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    if not __debug__: raise RuntimeError('Run Python without -O')
    raw=json.loads((ROOT/'MANIFEST.json').read_bytes())
    for name,digest in raw.items():
        assert sha(ROOT/name)==digest,name
    print(len(raw),'release hashes match')
    f=S/'freeze27'
    cfg=json.loads((f/'freeze.json').read_bytes())
    for name,digest in cfg['sources'].items():assert sha(S/name)==digest,name
    panel=ROOT/'evidence/panel'
    lock=json.loads((panel/'lock.json').read_bytes())
    assert lock['arms']==cfg['arms']
    for name,digest in lock['sources'].items():assert sha(f/name)==digest,name
    assert len(list((f/'inputs').glob('*.gz')))==81
    print('Source snapshot and cohort hashes match')
    with tempfile.TemporaryDirectory() as folder:
        out=Path(folder)
        analyze.run(panel,out)
        for f in out.glob('*.csv'):
            orig=ROOT/'derived'/f.name
            if orig.read_bytes()!=f.read_bytes():
                pd.testing.assert_frame_equal(pd.read_csv(orig),pd.read_csv(f),rtol=1e-9,atol=1e-8,check_dtype=False)
    days=pd.read_csv(ROOT/'evidence/development/days.csv')
    ref=pd.read_csv(ROOT/'evidence/development/summary.csv')
    for arm in [analyze.J,analyze.L,analyze.G]:
        sub=days[days.name==arm]
        cols='N gen gen_ok A D A_drain'.split()
        ids=['bank','k']
        lhs=sub.groupby(ids)[cols].sum()
        rhs=ref[ref.name==arm].set_index(ids)[cols]
        assert len(lhs)==4 and len(sub)==144
        pd.testing.assert_frame_equal(lhs,rhs.sort_index(),check_dtype=False)
    roster=pd.read_csv(ROOT/'derived/days.csv')
    keys=lambda x:set(zip(x.site,x.day))
    for old in ('legacy/evidence/dev.csv','legacy/evidence/resource_jobs.csv','evidence/development/days.csv','legacy/evidence/full_jobs.csv'):
        assert not keys(roster)&keys(pd.read_csv(ROOT/old))
    x=pd.read_csv(ROOT/'legacy/evidence/dev_main.csv').query("panel=='original'").set_index('method')
    assert x.loc['rank.release',['N','E','D','A']].tolist()==[57342,1115,547,4253]
    assert x.loc['spread.release',['N','E','D','A']].tolist()==[57342,1712,781,4015]
    resource=pd.read_csv(ROOT/'legacy/evidence/resource_jobs.csv')
    rows=resource[resource.grid.str.startswith('m')].groupby(['grid','method'])[['N','A','D']].sum()
    for name,ds in {'rank.old':[259,230,163,160],'spread.old':[373,362,246,237],
                    'rank.only':[248,195,130,143],'spread.only':[332,265,213,224]}.items():
        assert rows.xs(name,level=1).D.tolist()==ds
    h=[json.loads(x) for x in (ROOT/'evidence/device_reproduction/pairs.jsonl').read_text().splitlines()]
    assert len(h)==18 and all(a['same_fg']and a['warm_match']and a['cold_match']and not a['layers']for a in h)
    print('PASS summary recount, cohort disjointness, development, original sweep and packaged device check')
if __name__=='__main__':main()
