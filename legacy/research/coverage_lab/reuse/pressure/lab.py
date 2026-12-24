from pathlib import Path
import sys
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))
from solve import *
from collections import Counter
from time import perf_counter
import metrics as mm
from donor_trial import retained
from counterfactual import intervene
import json,hashlib
def base(j,phase,location):
    def make(k):
        assert k=='keep'
        obj=frozen.model(j,location+'.keep','m20')
        return obj if phase=='legacy' else t.channels(obj,'bound')
    return make
def panel(phase):
    if phase=='transfer':return [j for j,p,g,m in json.loads((BASE.parent/'capacity'/'transfer-lock.json').read_bytes())['cells'] if p==50]
    seeds={j['seed']-2000000 for j in panel('transfer')}
    return [j for j in roster(phase) if j['seed'] in seeds]
def jobs_for(test):
    assert test in ['dev','all']
    return [(ph,j)for ph in ['legacy','transfer']for j in (panel(ph)if test=='dev'else roster(ph))]
def path(phase,name,j):
    return R/(phase+'_'+name)/(str(j['seed'])+'.gz')
def schedule(phase,j,arm,b,p,ref,creator,patcher=lambda obj:obj):
    x,z=simulation(j,b,p,ref,phase,'trial_'+arm,lambda ignore:patcher(creator(phase,j,arm)))
    x['row']['method']=arm
    return x,z
def commit_plan(test,arms,files,rule,version):
    combos=jobs_for(test)
    doc=dict(code={n:t.sha(R/n) for n in files},reference={n:t.sha(HERE/n) for n in ['solve.py','experiment.py','liveflow.py','ds_retire_gate.py','donor_trial.py','counterfactual.py']},tasks=[[ph,j['seed']]for ph,j in combos],arms=arms,rule=rule,stage=test)
    write(R/(version+'-plan.json'),doc)
    for ph in ['legacy','transfer']:
        for name in arms:(R/(ph+'_'+name)).mkdir(exist_ok=True)
    return [(ph,j,arms)for ph,j in combos]
def run_arms(cell,creator):
    ph,j,names=cell
    todo=[a for a in names if not path(ph,a,j).exists()]
    if not todo:return
    b,p,ref=setup(j,ph)
    for name in todo:
        x,z=schedule(ph,j,name,b,p,ref,creator)
        if name in ['spread','duration']:
            ori=ref[{'spread':'load','duration':'retire'}[name]]
            assert x['events']==ori['events'] and x['losses']==ori['losses']
            assert all(x['row'][k]==ori['row'][k]for k in ('D','A','ttft_p99','gpu','charged_network_gb'))
        emit(path(ph,name,j),x)

