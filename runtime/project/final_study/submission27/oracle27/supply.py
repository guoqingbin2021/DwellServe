"""Read-only trace capacities for certificates. IDs and task contents are never exported."""
import importlib.util
from pathlib import Path
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('offline_runs',P/'run.py')
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
base,v,json,fresh=mod.base,mod.v,mod.json,mod.fresh
from service import profile
from strict2 import UNIT
from concurrent.futures import ProcessPoolExecutor
def one(pair):
    ph,j=pair
    b,p=fresh(j)
    return str(j['seed']),dict(hosts=[[a,d]for g,a,d,m,u in b[3]],arrivals=[x[0]for x in b[7]],digest=b[-1],chunk=b[2].chunk,
        model=j['profile'],work_frac=b[6]['work_frac'],m0=b[6]['m0'],m1=b[6]['m1'],slo=b[6]['slo'])
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4)as pool:days=dict(pool.map(one,base.tasks('panel')))
    from notification_replay import costs
    print(len(days),UNIT,profile(),costs()['sequential8']/8)
    v.stable(P/'supply.json',dict(days=days,packet=profile(),unit=UNIT,rate=costs()['sequential8']/8))
