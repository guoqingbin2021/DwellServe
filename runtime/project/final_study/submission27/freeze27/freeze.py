"""Append-only milestone. This code does not run or select on test outcomes."""
from pathlib import Path
import json,hashlib,shutil,zipfile,random,datetime,collections
Q=Path(__file__).resolve().parent;H=Q.parent;J=H/'joint27';O=H/'outputs/DwellServe-Overleaf'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def seal(p,obj):
    b=json.dumps(obj,sort_keys=True,separators=(',',':')).encode()
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb')as handle:handle.write(b)
def run():
    cfg=json.loads((J/'proof/lock.json').read_bytes())
    src={(J/k.replace('\\','/')).resolve():v for k,v in cfg['sources'].items()}
    for p,v in src.items():assert sha(p)==v,p
    for p in ['target27/forecast.py','target27/driver.py','target27/page_test/bank.py','continuity27/elastic.py','restart27/loan.py','restart27/lean.py','restart27/renew.py','restart27/duration.py','restart27/durable.py','source27/ledger_probe.py','capacity27/churn.py','fuse27/fullcost.py','comatch27/curves.gz','joint27/selection.json','joint27/archive.sha256']:
        src[H/p]=sha(H/p)
    proof=Q/'frozen-source.zip'
    if not proof.exists():
        with zipfile.ZipFile(proof,'x',zipfile.ZIP_DEFLATED)as f:
            for p in sorted(src):f.write(p,p.relative_to(H).as_posix())
    b=Q/'before'
    if not b.exists():shutil.copytree(O,b)
    records=json.loads((Q/'inventory.json').read_bytes())
    prior={(u['site'],u['day']) for ph,u in json.loads((H/'target27/page_test/holdout.json').read_bytes())['tasks']}
    # Keep all eligible site-days. They may share the same dates across sites.
    eligible=sorted((s,d) for s,d,n,_ in records['pool'])
    assert not set(eligible)&prior
    tasks=[('out',dict(site=s,day=d,domain='trace',phase='transfer',profile='8B',seed=928700000+i,work_frac=.12))for i,(s,d)in enumerate(eligible)]
    seal(Q/'freeze.json',dict(created=str(datetime.datetime.now().astimezone().date()),archive=sha(proof),inventory=sha(Q/'inventory.json'),
        sources={p.relative_to(H).as_posix():v for p,v in src.items()},tasks=tasks,arms=['keep_joint_marg','both_load_marg','solid_joint_marg','menu_joint_marg','lease_joint_marg','hazard','keep_joint_gross','both_load_gross','jointsolid_joint_marg','jointmenu_joint_marg','legacyload_load_marg'],loads=[4,8],memory=20,
        rule='Joint is the primary research treatment. Prefer it for deployment if both loads exceed 60%, the generation rates are no worse by more than 2 percentage points and both A counts (window and drain) are no higher than Load. Else report the conflict, use Load as the conservative default if both rates exceed 60% and both A counts do not exceed the former lease. No replacement by other policies. A practical tie band is not an equivalence test.',
        tests='Analyze all eligible dates with no outcome exclusion. Resample whole calendar days jointly across sites and loads 30000 times, seed 92704, 99% percentile CIs on event-weighted generation rate differences and unique-session A. Report T, D, drain A, resources, missing data, gross-price pair, and joint-vs-depth controls. No retuning. Eligibility excludes recorded site/day combinations, not unseen sites or globally unseen dates.',
        provenance='Primary target is a disjoint public agent dataset. If inaccessible, report only distinct trajectories and disclose issue overlap. Use original Qwen3-8B token limits and both loads, repeat previous dates separately only if needed.'))
    print(len(src),len(eligible),len(set(d for s,d in eligible)),collections.Counter(s for s,d in eligible),sha(Q/'freeze.json'))
if __name__=='__main__':run()
