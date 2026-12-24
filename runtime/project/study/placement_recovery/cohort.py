"""Expected missed recovery attributable to assigning a second occupant plus mixed service risk."""
from cohort_fit import *
MORE=['double','no_foreground']
MAIN=BASE+list(ARMS)+SECOND+THIRD
def configure():
    protocol()
    tasks=manifest()
    paths=['cohort.py','cohort_fit.py','cohort.md','duration.json','later.json']+[f"training/double-{j['seed']}.json"for j in train()]
    cfg=dict(inputs={k:sha(R/k)for k in paths},training=estimate(),arms=MORE,original=jobs(),later=[t['j']for t in tasks])
    p=R/'cohort.json'
    if not p.exists():p.write_text(json.dumps(cfg,sort_keys=True),encoding='utf8')
    assert cfg==json.loads(p.read_bytes())
    print(sha(p),flush=True)
    return cfg
def paired(j,mode):
    assert mode in MORE
    c=fit_cost();g=estimate()
    assert g['two']>=g['one']
    class Pair(strategy(j,'duration')):
        def duration_cost(self,h,s):
            fore=super().duration_cost(h,s)
            seconds=fore/c['per_sec']
            share=min(1.,seconds/CAL['mean'])
            # The inherited primary term is LOSS*p. Use one common scale for all terms.
            risk=2*(g['two']-g['one'])*self.p(h)*share
            return (risk+fore*int(mode=='double'))*(LOSS/g['one'])
    return Pair
def worker(x):
    j,mode=x
    extra=j['phase']=='train'
    out=file(j,mode)if extra else R/'results'/f"{j['seed']}-{mode}.json.gz"
    if out.exists():return
    ref=get_later(j,'base_bound')if extra else old(j)
    pack=d.clean_inputs(j)
    assert pack[-1]==ref['digest']
    pred={(i,t):p for i,t,p in get_later(j,'score')['pred']} if extra else scores(j['seed'])
    with patch.object(decision,'scores',lambda seed:pred):
        z=d.runone(j,pack,'base.full',paired(j,mode))
    check(z,ref)
    z.update(method=mode)
    persist(out,z)
def final(cfg):
    for stage,arms,fn in [('original',MAIN,pull),('later',NAMES,get_later)]:
        prefix=stage+'_complete_'
        data=analyze(cfg[stage],arms+MORE,fn,prefix)
        pre=[('duration',a)for a in arms if a!='duration']
        if stage=='original':pre+=PAIRS+[('marginal',a)for a in BASE+list(ARMS)+SECOND if a!='marginal']
        pairs=[('double',a)for a in arms+['no_foreground']]
        v=infer(data,pre+pairs,['D','A'],513691,prefix+'intervals')
        print(v.query("block==1 and method=='double'and reference in ['rank','base_bound','spread','duration','no_foreground']")[['reference','metric','total','low','high']].round(2).to_string(index=False))
if __name__=='__main__':
    cfg=configure()
    if 'report'not in sys.argv:launch(worker,[(j,a)for k in ['original','later']for j in cfg[k]for a in MORE],25)
    final(cfg)
