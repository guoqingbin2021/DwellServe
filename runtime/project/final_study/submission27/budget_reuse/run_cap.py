"""Factorial test on the original roster with one extra, shared hard preparation envelope."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ds_budget_probe import ROOT,v,json,datetime,csv
from ds_budget_core import controller, SHARE
from arrival_cap import constrained
from service import profile, UNIT
import weekend
from math import floor
def calibrate():
    seeds=set(json.loads((ROOT/'prices.json').read_bytes())['seeds'])
    with (ROOT.parent/'repo/analysis/cost_jobs.csv').open()as fp:
        x=[r for r in csv.DictReader(fp)if r['percent']=='100'and r['arm']=='keep'and int(r['seed']) in seeds]
    assert len(seeds)==len(x)==72
    n=sum(int(r['N'])for r in x)
    return (floor(3.6e9*sum(float(r['gpu'])-float(r['R'])for r in x)/n),
            floor(1e9*sum(float(r['network'])for r in x)/n))
ARMS=[('keep',False,1.),('retire',True,1.),('same',False,SHARE),('price',True,SHARE)]
def one(cell):
    path,ph,j,caps,tag=cell
    dst=path/f"{j['seed']}.gz"
    if dst.exists():
        assert v.getfile(dst)['tag']==tag
        return
    if ph in ('legacy','transfer'):
        b,p,_=v.setup(j,ph);kind=ph
    else:
        b,p=(weekend.patched if datetime.date.fromisoformat(j['day']).weekday()>=5 else v.getwork)(j)
        kind='transfer'
    out={};prior=None
    for variant,release,fraction in ARMS:
        def make(*_):
            base=v.base(j,kind,'spread')('keep')
            cls=controller(base,release=release,fraction=fraction)
            # Retain only the common, read-only accounting metrics.
            return v.wrap(v.build(constrained(cls,*caps,profile(),UNIT),False,False),'keep')
        x,z=v.execute(j,100,'m20',variant+'_limit',b,p,make,prior)
        if prior is None:prior=z
        x['row']['method']=variant
        r=v.mm.row_for(variant,x)
        r.update(z['quota'],phase=ph,digest=z['digest'],timing=z['timing_digest'],
                 released=z['changes'].get('released',0),H=z['H'],pack=z['stream_work_h'])
        assert not r['leases'] and not r['held'] and abs(r['gpu']-r['R']-r['H']-r['pack'])<1e-6
        r['bg_over']=int((r['H']+r['pack'])*3.6e9>r['gpu_us']+1e-3)
        out[variant]=dict(row=r,events=x['events'])
    v.emit(dst,dict(rows=out,tag=tag))
if __name__=='__main__':
    caps=calibrate()
    tasks=v.jobs_for('all')+v.readplan()
    assert len(tasks)==782
    path=ROOT/('cap_sanity'if sys.argv[1]=='check'else'cap_run')
    path.mkdir(exist_ok=True)
    spec=dict(schedules=tasks,arms=ARMS,per_arrival_us_bytes=caps,code={n:v.digest(ROOT/n)for n in ['ds_budget_core.py','arrival_cap.py','run_cap.py']},rule='Additional symmetric budget test. Original eligibility, load, placement, memory, work, network and deadline fixed. Same causal preparation credits on each arrival through drain. No refunds. Work quoted at commitment plus packet fees, no admission or recovery cuts. Costs calibrated once as unrestricted Keep observed pooled background hours and traffic per session in the original 72 pilot jobs. All outcomes reported. Primary T; D/A and total GPU including mandatory recovery separate. Paired date and week, 36 simultaneous contrasts, 30k draws. Reused data only.')
    v.stable(path/'lock.json',spec)
    tag=v.digest(path/'lock.json')
    cells=[(path,ph,j,caps,tag) for ph,j in tasks]
    print(caps,len(cells),tag,flush=True)
    if sys.argv[1]=='check':
        for i in (12,280,451,617):
            one(cells[i]);print(i,flush=True)
    else:v.pool(one,cells,int(sys.argv[1]))
