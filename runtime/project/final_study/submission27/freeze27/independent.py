"""Read-only dataset viewer. Extract sizes, never interpret text as commands."""
from pathlib import Path
import sys,json,requests,time,hashlib,concurrent.futures as cf,gzip
from freeze import seal
Q=Path(__file__).resolve().parent;H=Q.parent;U=H.parents[2]
BASE='nebius/SWE-rebench-leaderboard-trajectories'
API='https://datasets-server.huggingface.co/rows'
OFFSETS=[int((i+.5)*18468/24) for i in range(24)]
def get(i):
    q=Q/'cache'/f'sample{i}.gz'
    if q.exists():return
    for turn in range(5):
        try:
            r=requests.get(API,params={'dataset':BASE,'config':'python_spring2026','split':'train','offset':i,'length':1},timeout=(12,38))
            if r.status_code==429:
                print('cooldown',i,flush=True)
                time.sleep(max(90,int(r.headers.get('Retry-After','90'))))
                continue
            r.raise_for_status()
            j=r.json();assert len(j['rows'])==1 and j['rows'][0]['row_idx']==i
            assert r.headers['X-Revision']=='ed7fa382d5a6bbdd1524a0fde184f76fc88982e8'
            q.write_bytes(gzip.compress(r.content,compresslevel=2,mtime=0))
            print(i,len(r.content),flush=True)
            return
        except (requests.exceptions.RequestException,ValueError) as e:print('retry',i,type(e).__name__,flush=True);time.sleep(12)
    raise RuntimeError(i)
def digest(x):return hashlib.sha256(x.encode()).hexdigest()[:16]
def sizes(msg):
    if isinstance(msg,str):return msg
    return json.dumps(msg,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def extract():
    sys.path.insert(0,str(U/'work/vendor'))
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(U/'work/weights/Qwen3-8B/tokenizer.json'))
    known=set();traces=set()
    for path in [*(U/'v5/datasets'/f'{n}.json'for n in ('agent','smith','new')),H.parent/'tasks.json',H.parent/'capacity/tasks.json',H/'tasks.json',*H.glob('*/tasks.json'),*H.glob('*/*/tasks.json')]:
        if Q in path.parents or 'tmp' in path.parts:continue
        for i,r in json.loads(path.read_bytes()):known.add(i);traces.add(str(r))
    for p in H.glob('**/issues.json'):
        if Q not in p.parents:known.update(json.loads(p.read_bytes()).get('selected',{}))
    rows=[];audit=[];seen=set()
    for i in OFFSETS:
        j=json.loads(gzip.decompress((Q/'cache'/f'sample{i}.gz').read_bytes()))
        for rec in j['rows']:
            x=rec['row'];key=digest(x['instance_id'])
            if key in seen or key in known:continue
            seen.add(key)
            t=json.loads(x['trajectory'])
            calls=[];pending=0;out=0
            def emit():
                nonlocal pending,out
                if out:calls.append([max(1,pending),out]);pending=out=0
            def length(s):return len(tok.encode(sizes(s),add_special_tokens=False).ids)
            for e in t['events']:
                mode=e['type']
                if mode=='prompt':
                    emit();pending+=sum(length(z.get('content',''))for z in e['messages'])
                elif mode=='tool_result':
                    emit();pending+=length(e.get('content',''))
                elif mode=='tool_call':out+=length(e.get('tool',''))+length(e.get('input',''))
                elif mode=='assistant_message':out+=length(e.get('content',''))
            emit()
            if not calls or str(calls)in traces:continue
            traces.add(str(calls));rows.append([key,calls]);audit.append([rec['row_idx'],key,digest(x['trajectory_id']),hashlib.sha256(x['trajectory'].encode()).hexdigest()])
    print('tasks',len(rows),'issues',len(seen),'turns',sum(len(r)for _,r in rows),flush=True)
    assert len(rows)>1
    seal(Q/'bank.json',rows);seal(Q/'data.json',dict(source=BASE,config='python_spring2026',n=len(OFFSETS),offsets=OFFSETS,revision='ed7fa382d5a6bbdd1524a0fde184f76fc88982e8',known=len(known),selected=audit))
if __name__=='__main__':
    seal(Q/'sample-plan.json',dict(positions=OFFSETS,note='Uniform midpoint sample across the entire split. Initial contiguous pilot covered two issues, no policy executed. Remove duplicate issues or exact prior paths, never select on runtime outcomes.'))
    with cf.ThreadPoolExecutor(2)as p:list(p.map(get,OFFSETS))
    extract()
