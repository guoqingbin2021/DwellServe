"""Lock a hardware experiment and the analysis rules ahead of its timed executions."""
from pathlib import Path
import json,hashlib,random,sys
R=Path(__file__).resolve().parent
H=R.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
    t=json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n'
    if p.exists():assert t==p.read_text(encoding='utf8'),p
    else:
        with p.open('x',encoding='utf8',newline='\n')as f:f.write(t)
def jobs():
    rows=[]
    for phase in (0,1):
        run=[]
        for b in (1,2):
            for i,c in enumerate([2688,5632,8320]):
                for a,age in enumerate([16,64,192]):
                    j=(b-1)*9+3*i+a
                    x=[128,512,1536][(i+a+b-1)%3]
                    job=dict(id=18*phase+j,phase=['cal','test'][phase],pair=j,b=b,ctx=c,x=x,
                             tick=[.125,.5,.875][(i+2*a+b-1)%3],n=age,
                             primary=0,warm=1+(j+phase)%2,cold=2-(j+phase)%2,seed=930015+j+phase*100,
                             fg=[1280,2560][:b],extra=8)
                    run.append(job)
        random.Random(421735+phase).shuffle(run);rows.extend(run)
    return rows
def lock():
    c=json.loads((H/'freeze27/freeze.json').read_bytes())
    assert all(sha(H/k)==v for k,v in c['sources'].items())
    p=dict(programs={s:sha(H/s) for s in ['freeze27/freeze.json','freeze27/test/lock.json',
        'restart27/fast.py','restart27/broadcast.py','restart27/live.py','restart27/fixed_batch.py',
        'restart27/sealed.py','restart27/durable.py','restart27/ds_rates.py','fuse27/mixed.py',
        'fuse27/kernel.py','fuse27/fclock.py','live27/plan.py','live27/run.py']},
        description='Single host, actual process termination. One primary, paired surviving receivers, identical foreground histories. Only one receiver prepares a copy. These are alternative recoveries, not simultaneous successes in a single deployment. No time is removed from the observed path. Pressure b is foreground streams per receiver, not a fraction of the previous replay arrival rate.',
        inputs='Deterministic synthetic snippets encoded with local Qwen3 tokenizer. Continue fixed token counts ignoring EOS. Left context resident. Input and all live outputs go through the coordinator. Every second from fixed phase after first token send only known history up to prompt or last sealed 128 boundary, excluding the latest output. Always request a grant if capacity allows. This is an opportunity probe of the common engine, not the policy.',
        metrics='Primary outcome is exact 8-token continuation and actual issue-to-first plus injection-to-next at most 1 s. Require matching original committed history. Secondary outcomes include cut-only success, dispatch, prefix completion and survival, foreground gaps and stalls, modeled-delay sensitivity, traffic and step cost. Compare paired outcomes, retaining zero-copy cases. No exclusion after timing. No performance inference on 81-site-day rates.',
        prediction='Use frozen CPU prefill, concurrent factor, batched decoder and incremental rates on the same shapes. Distinguish conditional predictions from a full scheduler rerun. Report measured process delay separately from recorded 295 ms sensitivity. Compare time and outcome errors. First matrix calibrates multiplicative median factors for positive component durations, second matrix tests identical shapes with different synthetic text and devices swapped. No updating the frozen controller. Do not apply hardware timing to the full panel if the paths differ or prediction quality is poor.',
        split='18 calibration, 18 held checks. Estimate uncertainty by resampling shape pairs only. Descriptive 95% intervals. No population or per-policy claim. Engineering checks fail on any mismatch, or if median absolute relative error exceeds 20% for held recovery. Preserve failed attempts separately.',
        jobs=jobs())
    save(R/'plan.json',p);return p
if __name__=='__main__':print(len(lock()['jobs']))
