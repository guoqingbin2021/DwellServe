from ds_binding import *
from ds_guard import build
from safety import safe
from profile_cost import mixed
def candidate(j,method,g):
    a={'risk':'rank.release','load':'spread.release','keep':'duration.keep','old':'duration.old','repair':'duration.step'}.get(method,CAND)
    b=channels(model(j,a,g),'bound')
    if method=='gate':return safe(b)
    if method in ('guard','simple','unique'):
        return safe(build(b,mixed,decision.LOSS,decision.COVER,'guard' if method=='unique' else method),throttle=method=='unique')
    if method in ('joint','place','no_pair'):
        return build(b,mixed,decision.LOSS,decision.COVER,method)
    return b
def piece(j,methods,folder,g='m20'):
    folder=P/folder
    dest=folder/f"{j['seed']}-{g}.json"
    if dest.exists():return
    b,score=get(j);ref=previous(j,CAND);rows=[]
    for method in methods:
        with patch.object(decision,'scores',lambda seed:score):z=d.runone(j,b,'base.full',candidate(j,method,g))
        check(z,ref,g)
        row=tidy(j,z,method,g,j['phase']);rows.append(row)
    stable(dest,rows)
def runner(arg):piece(*arg)
def report(folder):
    df=pd.DataFrame([r for f in (P/folder).glob('*-*.json')for r in json.loads(f.read_bytes())])
    df.to_csv(P/(folder+'.csv'),index=False)
    x=df.groupby(['panel','grid','method'])
    q=x[['N','D','A','E','exposed_exits','onsite','events2','timely2','gpu','charged_network_gb','gen','full','first_wait']].sum()
    q['T']=q.onsite*100/q.exposed_exits
    q['p99']=x.ttft_p99.median();q['mc']=x.decision_p99.median()
    print(q.round(3).to_string())
if __name__=='__main__':
    js=json.loads((P/'probe/plan2.json').read_bytes())['jobs']
    methods=['guard','gate','simple','unique']
    folder=sys.argv[1]
    (P/folder).mkdir(exist_ok=True)
    stable(P/folder/'plan.json',dict(jobs=js,methods=methods,code=[sha(P/f)for f in ['ds_guard.py','safety.py','ds_run2.py','ds_binding.py']],scope='development only. Same two binding controls; fixed 36 schedules.'))
    m.launch(runner,[(j,methods,folder)for j in js],18)
    report(folder)


