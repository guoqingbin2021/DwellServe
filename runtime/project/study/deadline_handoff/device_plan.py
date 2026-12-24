from pathlib import Path
from windows_policy import select
import gzip,json,hashlib,random
P=Path(__file__).resolve().parent
ROOT=P.parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def spec():
    examples=[e for v in json.loads(gzip.decompress((P/'opportunities.json.gz').read_bytes())) for e in v['examples']]
    assert len(examples)==47
    rand=random.Random(102813)
    rules=['min','suffix','whole','share']
    rand.shuffle(examples)
    cases=[]
    for i,e in enumerate(examples):
        plans={k:select(e['costs'],e['slack'],e['available'],e['step'],k)for k in rules}
        cases.append(dict(i=i,order=rand.sample(rules,4),off=rand.randrange(50000),plans=plans,**e))
    return dict(inputs={str(p.relative_to(P)):sha(p)for p in [P/k for k in ['windows_policy.py','device_plan.py','opportunity.py','opportunities.json.gz','probe.py','device.md']]},
        cards=[0,1,2],cases=cases)
if __name__=='__main__':
    plan=spec()
    with (P/'device.json').open('x')as f:json.dump(plan,f,sort_keys=True,indent=1)
    print(sha(P/'device.json'),len(plan['cases']))

