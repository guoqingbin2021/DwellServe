"""Optional, strictly data-only validation against the original trajectory source.
Use --fetch to retrieve missing offsets. Without that flag no connection is made.
"""
from pathlib import Path
import os,hashlib,json,gzip,sys,time,argparse
Q=Path(__file__).resolve().parent
def digest(x):return hashlib.sha256(x.encode()).hexdigest()[:16]
def sizes(msg):
    if isinstance(msg,str):return msg
    return json.dumps(msg,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def calls_from(t,tok):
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
    return calls
if __name__=='__main__':
    op=argparse.ArgumentParser()
    op.add_argument('--cache',type=Path,required=True)
    op.add_argument('--tokenizer',type=Path,required=True)
    op.add_argument('--fetch',action='store_true')
    opts=op.parse_args()
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(opts.tokenizer))
    data=json.loads((Q/'data.json').read_bytes());samples=json.loads((Q/'sample_flow.json').read_bytes())
    out=[]
    for i,key,tag,sha,status in samples:
        f=opts.cache/f'sample{i}.gz'
        if not f.exists() and opts.fetch:
            import requests
            f.parent.mkdir(exist_ok=True,parents=True)
            for _ in range(5):
                r=requests.get('https://datasets-server.huggingface.co/rows',params={'dataset':data['source'],'config':data['config'],'split':'train','offset':i,'length':1},timeout=55)
                if r.status_code!=429:break
                time.sleep(max(90,int(r.headers.get('Retry-After','90'))))
            r.raise_for_status();assert r.headers.get('X-Revision')==data['revision']
            f.write_bytes(gzip.compress(r.content,mtime=0))
        rec=json.loads(gzip.decompress(f.read_bytes()))['rows'][0]
        row=rec['row']
        assert rec['row_idx']==i and digest(row['instance_id'])==key and digest(row['trajectory_id'])==tag
        assert hashlib.sha256(row['trajectory'].encode()).hexdigest()==sha
        if status in ('kept','empty'):
            calls=calls_from(json.loads(row['trajectory']),tok)
            assert bool(calls)==(status=='kept')
            if calls:out.append([key,calls])
    assert json.loads((Q/'bank.json').read_bytes())==out
    print(len(out),'histories reproduced from original rows using published exclusion flags')
