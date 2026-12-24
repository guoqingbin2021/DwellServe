"""Additional issues on the same availability calendar. No controller training."""
from dispatch import *
LOAD,JOINT=ARMS
POLICIES=[*ARMS,*['off_'+a for a in ARMS],'risk','short_offer','boundary']
def boundary():
    src=inspect.getsource(ftrack.incremental)
    i=src.index('cand={upper}');z=src.index('for p in sorted(cand):',i)
    env=dict(vars(ftrack))
    exec(compile(src[:i]+'cand={c} if lo<c<=upper else set()\n                '+src[z:],'<boundary>', 'exec'),env)
    return env['incremental']
IN=boundary()
def rank(cls,method):
    class Priority(cls):
        def value(self,s,rho):
            offer=super().value(s,rho)
            if offer is not None:
                score,p,cost=offer
                # Same positive offers and receivers. The scheduler sorts score / cost.
                return (rho if method=='risk' else 1./p)*cost,p,cost
    return Priority
def run(args):
    j,k,tag=args;name=f"{j['seed']}-{k}-20.gz"
    dest=BASE/'issues'/name;assert sha(BASE/'inputs'/f"{j['seed']}.gz")==tag
    digest=sha(Path(__file__))+sha(BASE/'dispatch.py')+sha(BASE.parent/'scope27/switch.py')
    if dest.exists():
        assert read(dest)['code']==digest and read(dest)['source']==tag
        return
    obs={a:collections.Counter()for a in POLICIES}
    def build(j,a,pred):
        old=a.removeprefix('off_')
        with patch.object(ftrack,'incremental',OFF if a.startswith('off_')else IN if a=='boundary'else ftrack.incremental):
            cls=ORIG(j,old if old in ARMS else JOINT,pred)
            return sw.observe(rank(cls,a) if a in ('risk','short_offer') else cls,obs[a])
    with patch.object(rd,'Q',BASE):
        data=run_replay(j,k,POLICIES,build)
    assert all(obs[z]['chains']>0 for z in POLICIES) or all('ordered' in obs[z] for z in POLICIES)
    rows={}
    for a,y in data.items():
        r=y['row'];base=data[LOAD]
        for f in ('N','turns','timing'):assert base['row'][f]==r[f]
        assert set(y['mask'])==set(base['mask'])
        rows[a]=summarize_trace(a,compact(y),obs[a])
    stamp(dest,dict(code=digest,source=tag,rows=rows))
if __name__=='__main__':
    (BASE/'issues').mkdir(exist_ok=True)
    tasks=json.loads((BASE/'inputs/index.json').read_bytes())
    jobs=[(j,k,tag)for j,*_,tag in tasks for k in [4,6,8]]
    runall(jobs[:3] if 'smoke'in sys.argv else jobs,run,int(sys.argv[1]))
