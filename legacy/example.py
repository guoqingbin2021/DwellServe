"""Check whether a later grant on the same receiver needed a donor.
All measurements are read from the paired intervention table.
The synthetic checks exercise the online decision kernels only.
"""
import argparse,csv,sys,json
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path[:0]=[str(P/'analysis'),str(P/'kernels')]
from controller import behind,retire,primary_key,scan,reuse
from exchange_rule import cover
from backup import Receiver,offer,allocate

def explain(row):
    extra=int(row['charged'])
    assert 0<extra<=int(row['requested'])<=int(row['free'])
    out={k:row[k] for k in 'site day seed host receiver donor sid call state requested exit_time on_time source recipient'.split()}
    out['charged_positions']=extra
    out['shortfall_if_kept']=None
    if row['free_if_kept']:
        left=int(row['free_if_kept']);size=int(row['donor_if_kept'])
        d=int(row['requested'])-left
        if int(row['physical']):
            assert int(row['both']) and int(row['no_order']) and 0<d<=size
            out['shortfall_if_kept']=d
            out['donor_size']=size
    return out

def example():
    # Illustrative input. These mock ownership changes are not GPU fences.
    assert behind(1024,1100,[(1024,1032),(1050,1056)])==14
    assert not retire(13)and retire(14)and not retire(14,repair=True)
    candidates=[(1,.4,1,.01,False,1),(1,.6,0,.2,False,2)]
    assert min(candidates,key=lambda v:primary_key(*v))[-1]==2
    committed={(16,4):1}
    def fence(worker,session,version):
        assert committed[worker,session]==version
        committed[worker,session]+=1
        return worker,session
    x=dict(confirmed=1024,end=1100,outputs=[(1024,1032),(1050,1056)],active=True,busy=False,worker=16,session=4,version=1)
    assert scan([x],fence)==[(16,4)] and committed[16,4]==2
    assert reuse(5450,4199,3198)==1947
    assert cover(1947,[(4,4199),(8,1000),(9,999)])==(1999,2,(8,9))
    assert offer(new=True,delta=2686,memory=5450,cost=.6,work=1.,credit=1)
    assert allocate([Receiver(16,5450,0,1,0,0,0.,.04)],3198).node==16
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=714270000)
    args=p.parse_args()
    example()
    with (P/'evidence/attribution.csv').open(encoding='utf8')as f:
        results=[explain(r)for r in csv.DictReader(f) if int(r['seed'])==args.seed]
    print(json.dumps(results,indent=2))

