from weekend import *
from functools import lru_cache
@lru_cache(1)
def decision():
    return json.loads((H/'decisions.json').read_bytes())
def confirm(cell):
    ph,j=cell;seed=j['seed']
    dest=H/'receipts'/f'{seed}.json'
    if dest.exists():return
    b,p=patched(j) if dt.date.fromisoformat(j['day']).weekday()>=5 else getwork(j)
    v=decision()[str(seed)]
    bits=zlib.decompress(base64.b64decode(v[-1]))
    acts=bytes((bits[i//8]>>(i%8))&1 for i in range(v[1]))
    row,_,_=result(j,b,p,'retire',decisions=acts)
    ref=json.loads(gzip.decompress((H/'validation'/f'{seed}.gz').read_bytes()))['rows'][0]
    assert json.loads(json.dumps(row))==ref
    stable(dest,dict(seed=seed,actions=digest_bytes(acts),outcome=digest_bytes(json.dumps(row,sort_keys=True,separators=(',',':')).encode())))
if __name__=='__main__':
    (H/'receipts').mkdir(exist_ok=True)
    pool(confirm,readplan(),20)
