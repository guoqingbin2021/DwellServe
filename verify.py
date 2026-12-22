"""Offline verification. Recompute summaries in a temporary directory."""
from pathlib import Path
import os,sys,subprocess,statistics,json,hashlib,gzip,shutil,math,csv,tempfile,collections,base64,zlib
P=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError("Run without Python optimization")
sys.path[:0]=[str(P/'analysis'),str(P/'mesh')]
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
def load(path):return json.loads((P/path).read_bytes())
def rows(path):
    with (P/path).open(encoding='utf-8-sig',newline='')as raw:return list(csv.DictReader(raw))
def sha(b):return hashlib.sha256(b).hexdigest()
def lines(f):return [json.loads(line)for line in (P/f).read_bytes().splitlines()]
def digest(path):return sha((P/path).read_bytes())
def call(where,*args):subprocess.run([sys.executable,'-B',*args],cwd=P/where,check=True)
def same(a,b):
    if a==b:return True
    try:return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-9)
    except (ValueError,TypeError):return False
def tables():
    import confirm,budget,test_core
    test_core.run()
    call('kernels','-m','unittest','discover')
    with tempfile.TemporaryDirectory()as t:
        folder=Path(t)
        for name in ('validation_jobs.csv','cost_jobs.csv'):
            shutil.copyfile(P/'analysis'/name,folder/name)
        confirm.W=budget.W=folder
        budget.run()
        v=confirm.root()
        confirm.summary(v)
        budget.write('intervals',confirm.ci(v,False)+confirm.ci(v,True))
        for k in ('intervals','validation_summary','cost_mix','cost_measured'):
            x=rows('analysis/'+k+'.csv');y=rows(folder/(k+'.csv'))
            assert len(x)==len(y)
            for a,b in zip(x,y):
                assert a.keys()==b.keys() and all(same(a[q],b[q])for q in a),(k,a,b)
    print('PASS measured costs, mixtures, all final aggregates and 12 intervals')
def check_plan():
    p=load('protocol/freeze.json')
    lock=digest('protocol/freeze.json')
    assert lock=='bbaa6cab543406b170035f9c31bd9a870792fa88e3a16b96ae9cf0412c07038e'
    amend=load('protocol/weekend-lock.json')
    assert amend['parent']==lock and len(set(amend['seeds']))==87
    assert amend['code']==digest('research/submission27/weekend.py')
    assert digest('analysis/controller.py')==p['hashes']['controller.py']
    for f in ('validation.py','fair.py'):assert p['hashes'][f]==digest('research/submission27/'+f)
    audit=load('protocol/audit.json')
    assert len(audit['days'])==134 and not set(audit['history']).intersection(k[1]for k in audit['days'])
    assert {(j['site'],j['day'])for j in p['panels']['calendar']}=={(s,d)for s,d,n in audit['days']if n>=8}
    jobs={(str(j['seed']),a):(ph,j['day'],j['site'])for ph,js in p['panels'].items()for j in js for a in p['arms']}
    rec=load('evidence/receipts.json')
    events=collections.defaultdict(list)
    for r in rows('analysis/exits.csv'):
        a=events[r['seed'],r['arm']];n,u=int(r['lost']),int(r['timely'])
        assert int(r['exit'])==len(a)and 0<=u<=n<=2
        a.append([n,u])
    ret={}
    for r in rows('analysis/validation_jobs.csv'):
        s=r['seed'];key=s,r['arm'];ev=events.pop(key,[])
        assert jobs.pop(key)==(r['panel'],r['day'],r['site'])
        assert len(ev)==int(r['departures'])and sum(n>0 for n,u in ev)==int(r['exposed_exits'])
        assert sum(u/n for n,u in ev if n)==float(r['onsite'])
        assert sum(n for n,u in ev)==int(r['loss'])and sum(u for n,u in ev)==int(r['within'])
        assert sum(n==2 for n,u in ev)==int(r['multi'])
        if key[1]=='retire':
            ret[s]=r;v={}
            for k,val in r.items():
                if k=='panel':continue
                if k in ('day','site','arm','actions','timing','digest'):v[k]=val
                else:v[k]=json.loads(val)
            h=sha(json.dumps([v,ev],sort_keys=True,separators=(',',':')).encode())
            assert rec[s]==dict(seed=int(s),actions=r['actions'],outcome=h),s
    assert not events and not jobs and len(ret)==len(rec)==350
    print('PASS frozen roster, amendment, 1,750 jobs, 10,875 departures, 350 replay receipts')
    return ret
def mesh(ret):
    import service,model
    log=(P/'evidence/mesh.txt').read_text().splitlines()
    sh={int(q.split()[1]):q.split()[2]for q in log if q.startswith('SHARD ')}
    recorded=[json.loads(q.split(' ',1)[1])for q in log if q.startswith('DECISION ')]
    decisions=load('evidence/actions.json')
    assert len(recorded)==350 and {str(x[0]):x for x in recorded}==decisions
    totals=[0]*6
    for k in range(16):
        h,part=service.decide_part(k);assert h==sh[k]
        for row in part:
            s=str(row[0]);r=ret.pop(s)
            raw=zlib.decompress(base64.b64decode(row[-1]))
            saved=decisions[s]
            assert row[:-1]==saved[:-1]and raw==zlib.decompress(base64.b64decode(saved[-1]))
            bits=bytes((raw[i//8]>>(i%8))&1 for i in range(row[1]))
            assert sha(bits)==r['actions'] and row[5]==int(r['local'])and row[6]==int(r['paid'])
            totals=[x+y for x,y in zip(totals,row[1:-1])]
    assert not ret and totals==[532286,33139,0,0,66949,44375621]
    for loadval in (75,100):
        total,states=model.prepare(4096,loadval,'recorded')
        v=model.combine(4096,total,[model.check_local(i,4096,y) for i,y in enumerate(states)])
        assert v==json.loads(next(q.split(' ',2)[2]for q in log if q.startswith(f'SNAPSHOT {loadval} ')))
    print('PASS 16 shards, 532286 choices, 33139 releases and both 4096-worker capacity snapshots')

def interventions():
    import check_exchange as solver
    solver.audit()
    archive=load('exchange/actions.json')
    total=grants=0
    for i in range(16):
        with gzip.open(P/f'exchange/inputs{i}.gz','rb')as f:
            for ln in f:
                seed,offers=json.loads(ln)
                r=archive.pop(str(seed));v=json.loads(zlib.decompress(base64.b64decode(r[-1])))
                assert r[0]==seed and len(offers)==len(v)==r[1]
                for case,sol in zip(offers,v):
                    assert sol==solver.choose(case)==solver.exhaustive(case)
                    total+=1;grants+=int(sol is not None)
    assert (len(archive),total,grants)==(0,13135,10447)
    for r in rows('evidence/counts.csv'):
        links=[q for q in rows('evidence/attribution.csv')if q['phase']==r['phase']]
        assert len(links)==int(r['cases'])
        for a,b in [('pair','both'),('no_order','no_order'),('physical','physical')]:
            assert sum(int(q[b])for q in links)==int(r[a])
        for q in links:
            assert int(q['both'])==int(q['source']==q['recipient']=='gain')
            if int(q['physical']):
                f=int(q['free_if_kept']);s=int(q['donor_if_kept'])
                assert int(q['no_order'])and f<int(q['requested'])<=f+s
        assert sum(q['source']=='harm'for q in links)==int(r['source_harm'])
    for r in rows('evidence/direct_summary.csv'):
        links=[q for q in rows('evidence/direct_veto.csv')if q['phase']==r['phase']]
        assert len(links)==int(r['linked']) and sum(q['result']=='gain'for q in links)==int(r['gain'])
    print('PASS 13135 exact exchange decisions, 2000 random cases, 97 and 31 intervention records')
def device():
    import statistics as st
    protocol=load('device/protocol.json')
    assert digest('device/slot.py')==protocol['code']and digest('device/duo.json')==protocol['weights']
    obs=lines('device/observations.jsonl')
    assert len(obs)==54 and all(r['layers']==36 and r['next_token'] and r['continuation']for r in obs)
    assert len({(r['seed'],r['arm']) for r in obs})==54
    for seed in {r['seed']for r in obs}:
        pair={r['arm']:r for r in obs if r['seed']==seed}
        assert pair['retire']['elapsed_ms']<=1000<pair['keep']['elapsed_ms']
    for n in protocol['lengths']:
        for arm in ('keep','retire'):
            z=[r for r in obs if r['n']==n and r['arm']==arm]
            assert len(z)==9 and set(q['gap']for q in z)==set(protocol['gaps'])
            print('slot',n,arm,'setup and resume ms',*[round(st.median(q[k]for q in z),3) for k in ('setup_ms','elapsed_ms')])
    assert sum(q['elapsed_ms']+294.52<=1000 for q in obs)==18
    meta=load('device/paired-meta.json')
    assert digest('device/duo.py')==meta['code'] and digest('device/paired.jsonl')==meta['sha']
    both=lines('device/paired.jsonl')
    assert len(both)==144 and all(z['layers']==36 and z['continuation']and z['next']for z in both)
    for a in (0,1):
        times=collections.defaultdict(list)
        for q in both:
            if q['split']==a:times[q['n'],q['ix'],q['rep']].append(q['elapsed'])
        assert len(times)==36 and all(len(v)==2 for v in times.values())
        assert [sum(max(v)+lag<=1 for v in times.values()) for lag in (0,.29452)]==[[24,20],[36,25]][a]
    old=rows('evidence/a40_original.csv')
    assert len(old)==75 and all(r['restored']==r['next_layers']=='36' and r['continuation']=='True' for r in old)
    assert [sum(r['missing']=='14' and float(r[k])<=1 for r in old) for k in ('seconds','plus_notice')]==[14,1]
    hosts=rows('evidence/two_host.csv')
    assert len(hosts)==144 and all(int(r['head'])==1 for r in hosts)
    for a in ('replay8','retain4'):
        u=[x for x in hosts if x['arm']==a]
        assert len(u)==24 and all(r['layers']=='36'and int(r['same'])for r in u)
    print('PASS 54 single-slot, 144 paired recovery, 75 historical A40 and 144 two-host records')
def main():
    checks=load('manifest.json')
    for fn,h in checks.items():
        assert (P/fn).resolve().is_relative_to(P)and digest(fn)==h,fn
    print('PASS',len(checks),'checksums')
    mesh(check_plan());interventions();device();tables()
    print('All offline checks passed.')
if __name__=='__main__':main()

