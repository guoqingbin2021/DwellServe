from balance import *
from paired_choice import launcher,analyze,infer,BASE,pull,PAIRS
from functools import lru_cache
SECOND=['marginal','first_only','reset_only','minimax']
PRICE=parameters()['paid']
def spec():
    original=json.loads((R/'plan.json').read_bytes())
    now=launcher.config()
    extra=set(now['source'])-set(original['source'])
    assert extra=={f"placement_recovery/fit/menus-{j['seed']}.json.gz" for j in train()}
    for name in extra:now['source'].pop(name)
    assert now==original and sha(R/'plan.json')=='ef08e70e6ff3ea04397e47fc5945a9e8c140e8ee92d0ef189120092b0b0c9c5e' 
    src=['balance.py','balance.json','marginal.py','marginal.md','paired_choice.py','plan.json']+[f"fit/menus-{j['seed']}.json.gz" for j in train()]
    assert json.loads((R/'balance.json').read_bytes())==parameters()
    cfg=dict(inputs={k:sha(R/k)for k in src},arms=SECOND,jobs=jobs())
    p=R/'marginal.json'
    if not p.exists():
        with p.open('x')as f:json.dump(cfg,f,sort_keys=True)
    assert cfg==json.loads(p.read_bytes())
    print('second',sha(p),flush=True)
    return cfg
def rule(j,mode):
    assert mode in SECOND
    if mode=='minimax':return balanced(j,'balanced',PRICE)
    class Placement(balanced(j,'balanced',dict(price=0.,take=0.))):
        def choose(self,s,need,exclude,src):
            self.use_recovery_price=mode=='marginal' or (mode=='first_only')==(src is None)
            return super().choose(s,need,exclude,src)
        def seat(self,h,need,staying):
            if not self.use_recovery_price:return 0.
            return super().seat(h,need,staying)
    return Placement
@lru_cache(3)
def get(t):return source(json.loads(t))
def runarm(item):
    j,mode=item;seed=j['seed'];p=R/'results'/f'{seed}-{mode}.json.gz'
    if p.exists():return
    task,pack=get(json.dumps(j,sort_keys=True))
    b=old(j)
    assert pack[-1]==b['digest']==read(R/'forecast'/f'{seed}.json.gz')['digest']
    z=d.runone(task,pack,'base.full',rule(j,mode))
    check(z,b)
    assert z['mem']==20 and z['work']==12 and z['speed']==100
    z.update(method=mode)
    persist(p,z)
def report(cfg):
    arms=BASE+list(ARMS)+SECOND
    df=analyze(cfg['jobs'],arms,pull,'second_')
    pairs=[('marginal',a)for a in arms if a!='marginal']
    z=infer(df,pairs,['D','A'],513686,'second_intervals')
    infer(df,pairs,['F','U','E','D_not_pre_late','gpu_h','charged_network_gb'],513686,'second_secondary')
    infer(df,PAIRS+pairs,['D','A'],513686,'combined')
    print(z[z.block==1][['reference','metric','total','low','high']].round(2).to_string(index=False))
if __name__=='__main__':
    cfg=spec()
    fix=R/'fix.json'
    a=dict(prior=sha(R/'marginal.json'), implementation=sha(R/'run_marginal.py'),diff='rename self.charge to self.use_recovery_price to avoid hiding the runtime charge method')
    if not fix.exists():fix.write_text(json.dumps(a))
    assert a==json.loads(fix.read_bytes())
    if 'report'not in sys.argv:launch(runarm,[(j,a)for j in cfg['jobs']for a in SECOND],25)
    report(cfg)



