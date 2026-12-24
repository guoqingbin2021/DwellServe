from pathlib import Path
import os,sys,datetime,json,csv,time
P=Path(__file__).resolve().parent
B=P.parent/'budget_reuse'
sys.path.insert(0,str(B))
from run_cap import v,weekend,profile,UNIT,constrained,controller,SHARE
sys.path.insert(0,str(P))
from match_rule import alternative
from ledger import select,billed
from profile_cost import factor
CAP=(3068456,96561068)
def inputs(ph,j):
    if ph in ('legacy','transfer'):
        b,p,_=v.setup(j,ph)
    elif ph in ('issues','calendar'):
        b,p=(weekend.patched if datetime.date.fromisoformat(j['day']).weekday()>=5 else v.getwork)(j)
    else:
        from reserve_bank import fresh
        b,p=fresh(j)
    return b,p
def create(j,ph,method,grid='m20'):
    primary,rule=method.split('.')
    base=v.frozen.model(j,primary+'.keep',grid)
    if ph!='legacy':base=v.t.channels(base,'bound')
    if rule in ('risk','hash'):base=alternative(base,rule,j['seed'])
    elif rule in ('same','price','retire','keep'):
        if rule!='keep':base=controller(base,release=rule in ('price','retire'),fraction=SHARE if rule in ('price','same')else 1.)
    elif rule in ('filter','moment','release'):
        if rule=='release':base=controller(base,release=True,fraction=1.)
        base=select(base,rule)
    else:
        from comparator import screen
        base=screen(base,rule,j)
    base=billed(base,factor)
    return v.wrap(v.build(constrained(base,*CAP,profile(),UNIT),False,False),'keep')
def simulate(ph,j,method,b,p,prior=None,grid='m20'):
    x,z=v.execute(j,100,grid,'replay_'+method,b,p,lambda *_:create(j,ph,method,grid),prior)
    x['row']['method']=method
    if grid=='m20':r=v.mm.row_for(method,x)
    else:
        r={k:x['row'][k]for k in ['N','D','A','E','peak','mean_mem','loss','within','onsite','exposed_exits','gpu','R','ttft_p99','seed','site','day']}
        r.update(network=z['charged_network_gb'],wait_sum=x['policy']['sum_wait'],arm=method)
    r.update(z['quota'],phase=ph,grid=grid,digest=z['digest'],timing=z['timing_digest'],H=z['H'],pack=z['stream_work_h'],
        released=z['changes'].get('released',0),departures=len(x['events']))
    assert r['peak']<=26000 and r['mean_mem']<=int(grid[1:])+1.e-5
    assert r['gpu_us']<=CAP[0]*r['N'] and r['wire_bytes']<=CAP[1]*r['N'] and abs(r['gpu']-r['R']-r['H']-r['pack'])<1e-6
    assert r['gpu_us']+1>=(r['H']+r['pack'])*3.6e9, (method,j,r['gpu_us'],(r['H']+r['pack'])*3.6e9)
    r.update(attachments=z['attachment_us'],after_reset=z['recover_span_checks'],all_D=x['policy']['all_D'],all_A=x['policy']['all_A'])
    return dict(row=r,events=x['events']),z
def one(cell):
    folder,ph,j,variants,tag,grid=cell
    dst=P/folder/f"{j['seed']}-{grid}.gz"
    if dst.exists():
        assert v.getfile(dst)['tag']==tag
        return
    b,p=inputs(ph,j)
    results={};prior=None
    for method in variants:
        item,z=simulate(ph,j,method,b,p,prior,grid)
        if prior is None:prior=z
        results[method]=item
    v.emit(dst,dict(rows=results,tag=tag))
def roster(stage):
    if stage=='pilot':return v.jobs_for('dev')
    if stage=='all':return v.jobs_for('all')+v.readplan()
    if stage=='fresh':
        from reserve_bank import heldout
        return heldout()
    raise ValueError(stage)
def run(folder,stage,methods,workers,grids,sources):
    q=P/folder;q.mkdir(exist_ok=True)
    tasks=roster(stage)
    plan=dict(stage=stage,tasks=tasks,arms=methods,cap=CAP,grids=grids,sources={n:v.digest(P/n)for n in sources},external={n:v.digest(B/n)for n in ['match_rule.py','arrival_cap.py','ds_budget_core.py']})
    v.stable(q/'lock.json',plan);tag=v.digest(q/'lock.json')
    cells=[(folder,ph,j,methods,tag,grid)for ph,j in tasks for grid in grids]
    print(tag,methods,grids,len(cells),flush=True)
    if workers==1:
        for c in cells:one(c)
    else:v.pool(one,cells,workers)
if __name__=='__main__':
    name,stage,n,methods,*extra=sys.argv[1:]
    run(name,stage,methods.split(','),int(n),['m20'],['strict2.py','ledger.py','core.py']+extra)
