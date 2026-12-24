"""Run only locked paired workloads and audit every timed-out session."""
from driver import *
import importlib.util
spec=importlib.util.spec_from_file_location("ds_short_claim",P/"balance.py")
run_policy=importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_policy)
class_for,allot,make,full,scores=run_policy.class_for,run_policy.allot,run_policy.make,run_policy.full,run_policy.scores
loader=importlib.util.spec_from_file_location("ds_input_bank",P/"bank.py")
bank=importlib.util.module_from_spec(loader)
loader.loader.exec_module(bank)
from functools import lru_cache
@lru_cache(1)
def check():
    c=read(P/'scores/lock.json')
    assert v.digest(P/'forecast.py')==c['source']
    return {i['file']:i for i in c['samples']}
@lru_cache(3)
def daymap(site):
    import csv
    d=defaultdict(list)
    with (P.parents[3]/'v5/datasets'/f'{site}.csv').open()as stream:
        for r in csv.DictReader(stream):
            d[r['day']].append((int(r['start'])*60,r['group']))
    return d
def checked(j,b,h):
    fname=f"{j['site']}-{j['day']}.gz"
    doc=check()[fname];assert doc['hosts']==sum(ts<86400 for g,ts,te,m,u in b[3]) and doc['digest']==v.digest(P/'scores'/fname)
    visible=[(ts,u)for g,ts,te,m,u in b[3] if ts<86400]
    assert visible==daymap(j['site'])[j['day']],(j,len(visible))
    assert all(ts>=86400 for g,ts,te,m,u in b[3][len(visible):])
    p=scores(j)
    assert set(h)==set(p)
    return p
def frozen(j,p):
    cfg=read(P/'choice.json')
    a=cfg['arm'];f=cfg['family']
    assert not a.startswith('bit')
    if f=='balance':return class_for(j,p,a)
    if f=='slot':return allot(j,p,a)
    if f=='aim':return make(j,p,a)
    raise ValueError(f)
def paired(parent,z):
    class Records(parent):
        def summary(self,*args):
            o=super().summary(*args)
            masks={i:0 for i in self.S}
            for tm,_,tt,hit,st,i in self.calls:
                if tt+st>1.:
                    masks[i]|=4+8*int(bool(hit))
                    if self.W['m0']<=tm<self.W['m1']:masks[i]|=1+2*int(bool(hit))
            for (i,t),x in solo(self).items():
                if x>1:masks[i]|=16
            z.update(masks)
            return o
    return Records
def run(arg):
    j,k,arms,tag=arg;name=f"{j['seed']}-{k}.gz";f=P/'check'/name
    if f.exists():assert read(f)['tag']==tag;return
    full_data,_=bank.fresh(j);b,_=thin(j,full_data,k)
    h=mod.refresh(j,[(g,t,None,m,u)for g,t,end,m,u in b[3]]);p=checked(j,b,h);flags={a:{}for a in arms}
    def model(a):
        parent=mod.make(j,'prior','online') if a=='online' else frozen(j,p)
        return paired(parent,flags[a])
    rows=execute(j,k,b,h,arms,model)
    for a,t in rows.items():
        assert len(flags[a])==t['row']['N']
        for i,fld in enumerate(('A','D','A_drain','all_D')):
            assert sum(bool(z&(1<<i))for z in flags[a].values())==t['row'][fld]
    a,b=map(flags.get,arms);assert a.keys()==b.keys()
    assert all(a[i]//16==b[i]//16 for i in a)
    prev=P/'aborted_check'/name
    if prev.exists():
        assert read(prev)['rows']==json.loads(json.dumps(rows,default=float))
    v.emit(f,dict(tag=tag,rows=rows,masks=Counter(str(32*a[i]+b[i])for i in a)))
def start():
    choice=read(P/'choice.json')
    for o,h in choice['sources'].items():assert v.digest(P/o)==h
    hold=read(P/'holdout.json')
    for o,h in hold['sources'].items():assert v.digest(P/o)==h
    jobs=bank.heldout();assert jobs==[(phase,j)for phase,j in hold['tasks']]
    group={(j['site'],j['day']) for j in panel()}
    sel=[(j,k)for _,j in jobs for k in ([4,8]if (j['site'],j['day'])in group else [4])]
    assert len(sel)==386
    sizes={(x['site'],x['day']):x['hosts'] for x in check().values()}
    sel.sort(key=lambda pair:-pair[1]*sizes[pair[0]['site'],pair[0]['day']])
    launch('check',['online',choice['arm']],run,int(sys.argv[1]),full+['choose.py','choice.json','holdout.json','split.py','bank.py','tasks.json','issues.json','forecast.py','confirm.py'],sel)
if __name__=='__main__':start()
