"""Lock a disjoint issue list before decoding SWE-smith transcripts. No model inference."""
from pathlib import Path
import hashlib,json,sys,os,random,collections
P=Path(__file__).resolve().parent
D=P.parents[2];W=D/'work';DATA=D/'v5/datasets'
os.environ['RAYON_NUM_THREADS']='5'
sys.path.insert(0,str(W/'vendor'))
from tokenizers import Tokenizer
import pyarrow.parquet as pq
def key(x):return hashlib.sha256(x.encode()).hexdigest()[:16]
def stable(p,o):
    v=json.dumps(o,separators=(',',':'),sort_keys=True)
    if p.exists():assert v==p.read_text()
    else:
        with p.open('x',encoding='utf8')as f:f.write(v)
def go():
    previous=[row for name in ('agent','smith','new')for row in json.loads((DATA/f'{name}.json').read_bytes())]
    previous+=json.loads((P.parent/'tasks.json').read_bytes())
    known={x for x,y in previous}|set(json.loads((P.parent/'issues.json').read_bytes())['selected'])
    previous+=json.loads((P.parent/'capacity/tasks.json').read_bytes())
    known.update(x for x,y in previous)
    known.update(json.loads((P.parent/'capacity/issues.json').read_bytes())['selected'])
    archived={str(y) for x,y in previous}
    files=sorted((W/'trace/SWE-smith-trajectories').rglob('ticks-*.parquet'))
    assert len(files)==8
    # First trajectory per issue in shard/row order. No conditioning on success or length.
    choices={}
    for i,f in enumerate(files):
        for r,u in enumerate(pq.read_table(f,columns=['instance_id'])['instance_id'].to_pylist()):
            h=key(u)
            if h not in known:choices.setdefault(h,(i,r))
    keep=random.Random(270118031).sample(sorted(choices),1024)
    stable(P/'issues.json',dict(seed=270118031,available=len(choices),selected={h:choices[h]for h in keep}))
    tok=Tokenizer.from_file(str(W/'weights/Qwen3-8B/tokenizer.json'))
    bank=[]
    for i,f in enumerate(files):
        idx=sorted(choices[h][1]for h in keep if choices[h][0]==i)
        rows=pq.read_table(f,columns=['instance_id','messages']).take(idx).to_pylist()
        for r in rows:
            h=key(r['instance_id']);assert h in keep and h not in known
            tr=json.loads(r['messages']);calls=[];pending=0
            msgs=[(m.get('system_prompt')or '')+(m.get('text') or m.get('content')or '')for m in tr]
            for m,x in zip(tr,tok.encode_batch(msgs,add_special_tokens=False)):
                n=len(x.ids)
                if n and m['role']in ('assistant','ai'):
                    calls.append([max(pending,1),n]);pending=0
                else:pending+=n
            if calls and str(calls)not in archived:bank.append([h,calls])
        print(i,len(bank),flush=True)
    assert len({h for h,c in bank})==len(bank)
    print('distinct issues',len(bank),'turns',sum(len(c)for h,c in bank))
    assert len(bank)>=1000 and len({str(y) for x,y in bank})==len(bank)
    stable(P/'tasks.json',bank)
if __name__=='__main__':go()



