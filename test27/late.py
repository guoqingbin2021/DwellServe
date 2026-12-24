"""Recover previously omitted first-miss labels with exact trace checks."""
from dispatch import *
def replay(t):
    j,k=t;name=f"{j['seed']}-{k}-20.gz";old=BASE.parent/'scope27/panel'/name
    fname=BASE/'late'/name
    if fname.exists():
        assert read(fname)['old']==sha(old) and read(fname)['code']==sha(Path(__file__))
        return
    prev=read(old)
    def build(j,a,pred):
        assert a.startswith('off_')
        with patch.object(ftrack,'incremental',OFF):
            return ORIG(j,a[4:],pred)
    result=run_replay(j,k,list(prev['off']),build);why={}
    for a,y in result.items():
        for field in ['mask','detail','diag']:assert prev['off'][a][field]==y[field]
        for f in ['N','gen_ok','gen','A','D','timing','gpu_us','wait99','A_drain']:assert prev['off'][a]['row'][f]==y['row'][f]
        assert set(y['why'])=={i for i,m in y['mask'].items()if m&1}
        why[a]=y['why']
    stamp(fname,dict(old=sha(old),code=sha(Path(__file__)),why=why))
if __name__=='__main__':
    (BASE/'late').mkdir(exist_ok=True)
    tasks=json.loads((C/'lock.json').read_bytes())['tasks']
    runall(tasks if 'test'not in sys.argv else tasks[:1],replay,int(sys.argv[1]))
