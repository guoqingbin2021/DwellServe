"""All 24 historical trace days from the pre-existing second development panel, no refitting."""
from duration import *
import decision
from unittest.mock import patch
from paired_choice import export
EX=R/'later'
NAMES=['base_bound','base_load','base_risk','rank','spread','flat','duration','duration_seat']
def manifest():
    assert sha(R/'duration.json')=='833003f2210a99a4d3bc78a6d2dc9be94248f300d7e4c6f6e909d9fe93e66f0a'
    tasks=[v for v in json.loads((PREV/'bridge.json').read_bytes())['tasks'] if v['tag']=='prior'and v['j']['domain']=='trace']
    assert len(tasks)==24 and min(t['j']['day'] for t in tasks)>max(j['day']for j in jobs())
    spec=dict(tasks=tasks,arms=NAMES,paths={k:sha(R/k)for k in ('later.py','duration.json','duration.py','decision.py','balance.py','paired_choice.py')},
        question='Repeat the designated duration algorithm without training on any later samples. Compare A and D separately on all prior 24 JPL development schedules, no pooling; 14 contrasts with 30000 draws and seven-day sensitivity. Do not use these outcomes to fit new parameters.')
    f=R/'later.json'
    if not f.exists():f.write_text(json.dumps(spec,sort_keys=True),encoding='utf8')
    assert json.loads(f.read_bytes())==spec
    print('later',sha(f),flush=True)
    return tasks
def file(j,a):return EX/f"{j['seed']}-{a}.json.gz"
def get_later(j,a):return read(file(j,a))
def do(task):
    j=task['j'];s=j['seed']
    p=d.clean_inputs(j)
    ref=PREV/'bridge'/f'{s}-bound_safe.json.gz'
    b=read(ref)
    assert p[-1]==task['digest']==b['digest'] and j['phase']=='train'
    file(j,'base_bound').write_bytes(ref.read_bytes())
    unit,vals=ft.rows(j,[(g,t,None,m,u) for g,t,_,m,u in p[3]])
    assert unit==60
    persist(file(j,'score'),dict(seed=s,digest=p[-1],pred=[[i,t,v]for (i,t),v in vals.items()]))
    with patch.object(decision,'scores',lambda seed:vals):
        for name in NAMES[1:]:
            dst=file(j,name)
            if dst.exists():continue
            if name.startswith('base_'):c=make_controller(name[5:],'safe')
            elif name in ('rank','spread'):c=controller(j,name)
            else:c=strategy(j,name)
            z=d.runone(j,p,'base.full',c);check(z,b)
            z.update(method=name)
            persist(dst,z)
if __name__=='__main__':
    protocol();tasks=manifest();EX.mkdir(exist_ok=True)
    launch(do,tasks,22)
    df=analyze([v['j']for v in tasks],NAMES,get_later,'later_')
    z=infer(df,[('duration',a)for a in NAMES if a!='duration'],['D','A'],513689,'later_intervals')
    print(z[z.block==1][['reference','metric','total','per10k','low','high']].round(2).to_string(index=False))
