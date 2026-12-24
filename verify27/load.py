"""Selection from no-interruption, no-protection runs only."""
from pathlib import Path
import hashlib,sys,statistics,json,collections,gzip
Q=Path(__file__).resolve().parent
def read(f):return json.loads(gzip.decompress(f.read_bytes()))
def compute(base):
    records=[]
    for k in range(1,9):
        days=[read(p)for p in sorted(base.glob(f'*-{k}.gz'))]
        assert len(days)==81 and len({v['j']['day']for v in days})==37
        stats=[z['runs']['Bare-safe'] for z in days]
        v=[s['row']for s in stats];n=sum(r['N']for r in v)
        assert all(d['k']==k and list(d['runs'])==['Bare-safe'] for d in days)
        assert all(r['D']==r['E']==r['loss']==r['gpu_us']==0 for r in v)
        q=statistics.median(r['wait99']for r in v);p=sum(r['wait1']<=.05*r['N'] for r in v)
        records.append(dict(k=k,N=n,median_p99_s=q,pass_days=p,stable=bool(q<=1 and p>=.75*81),
            A=sum(r['A']for r in v),wait1=sum(r['wait1']for r in v),solo=sum(r['solo_late']for r in v),
            grace_s=sum(s['grace_s']for s in stats),in_window=sum(s['timely_turns']for s in stats)))
    hi=max([v['k']for v in records if v['stable']],default=0)
    sel=sorted(set([1,(hi+1)//2,hi,min(8,hi+1),4,8]))if hi else[1,2,4,8]
    return dict(records=records,selected=sel,top=hi,protocol=hashlib.sha256((Q/'protocol.json').read_bytes()).hexdigest())
if __name__=='__main__':
    lock=compute(Q/'capacity')
    dst=Q/'load_lock.json'
    if dst.exists():assert json.loads(dst.read_bytes())==lock
    else:dst.write_text(json.dumps(lock,indent=1)+'\n')
    print([(r['k'],round(r['median_p99_s'],3),r['pass_days'],r['stable'])for r in lock['records']],lock['selected'])
