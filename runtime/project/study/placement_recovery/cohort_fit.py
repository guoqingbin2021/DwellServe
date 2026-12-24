"""Use only the same 9 training schedules, with the original foreground guard."""
from later import *
def sample(j):
    out=R/'training'/f"double-{j['seed']}.json"
    if out.exists():return
    z=run(j,make_controller('bound','safe'))
    check(z,old(j));assert z['D']==read(R/'fit'/f"{j['seed']}.json.gz")['stats']['D']
    v=Counter()
    for e in z['exits_detail']:
        k=len(e['loss'])
        assert k in (0,1,2)
        v[f'exits{k}']+=1
        for x in e['loss']:
            v[f'total{k}']+=1;v[f'miss{k}']+=int(not x['within'])
    out.write_text(json.dumps(dict(seed=j['seed'],counts=v,digest=z['digest'])),encoding='utf8')
def estimate():
    c=sum([Counter(json.loads((R/'training'/f"double-{j['seed']}.json").read_bytes())['counts'])for j in train()],Counter())
    assert c['total1']+c['total2']==85 and c['miss1']+c['miss2']==50
    return dict(counts=c,one=(c['miss1']+1)/(c['total1']+2),two=(c['miss2']+1)/(c['total2']+2))
if __name__=='__main__':
    launch(sample,train(),9)
    print(estimate())
