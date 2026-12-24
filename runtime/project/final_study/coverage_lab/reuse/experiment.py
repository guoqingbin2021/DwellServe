from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from original_check import *
from resource_reuse import tracked
import gzip,os
cfg=json.loads((BASE/'original-plan.json').read_bytes())
jobs=cfg['jobs']
def setup(j,phase):
    if phase=='legacy':
        b,p,_=frozen.pack(json.dumps(j,sort_keys=True))
        ref=json.loads((BASE/'original'/f"{j['seed']}.json").read_bytes())
    else:
        b,p,_=t.workload(j,100)
        ref=json.loads(next(BASE/n/f"{j['seed']}.json" for n in ('screen','extra') if (BASE/n/f"{j['seed']}.json").is_file()).read_bytes())
    return b,p,ref
def emit(path,x):
    body=gzip.compress(json.dumps(x,separators=(',',':'),allow_nan=False,sort_keys=True).encode(),compresslevel=2,mtime=0)
    part=path.with_suffix('.part');part.write_bytes(body);part.replace(path)
def getfile(path):return json.loads(gzip.decompress(path.read_bytes()))
def simulation(j,b,p,ref,phase,name,model):
    def builder(j,n,g):
        def policy(k):
            if phase=='legacy':return frozen.model(j,BASELINE.get(k,'duration.release'),g)
            return t.candidate(j,k,g)
        return model(policy)
    x,z=execute(j,100,'m20','measure_'+name,b,p,builder)
    x['row'].update(method=name,panel=phase)
    x.update(z['reuse'])
    if name in ref:
        r=ref[name]
        assert x['events']==r['events']and x['losses']==r['losses']
        for k in ('N','D','A','released','within','gpu','charged_network_gb','ttft_p99','timing_digest','digest'):
            assert x['row'][k]==r['row'][k],k
    for k in ('N','digest','timing_digest','exits','grid','day','site','rate'):
        assert x['row'][k]==ref['retire']['row'][k],k
    return x,z
def audit(cell):
    j,phase,arm=cell
    dest=HERE/(phase+'_'+arm)/(str(j['seed'])+'.gz')
    if dest.exists():return
    b,p,ref=setup(j,phase)
    model=lambda policy:tracked(wrap(policy('retire'),arm))
    x,_=simulation(j,b,p,ref,phase,arm,model)
    emit(dest,x)
def roster(phase):
    if phase=='legacy':return jobs
    return [dict(j,phase='transfer',seed=j['seed']+2000000)for j in jobs]
def simple(phase,arm):
    c=Counter();files=list((HERE/(phase+'_'+arm)).glob('*.gz'))
    for f in files:c.update(getfile(f)['stats'])
    print(phase,arm,len(files),dict(c),flush=True)
if __name__=='__main__':
    phase,name=sys.argv[1:3]
    (HERE/(phase+'_'+name)).mkdir(exist_ok=True)
    js=roster(phase)
    if sys.argv[3]=='check':audit((js[-1],phase,name))
    elif sys.argv[3]!='report':pool(audit,[(j,phase,name)for j in js],int(sys.argv[3]))
    simple(phase,name)
