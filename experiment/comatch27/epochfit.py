"""Anonymized conditional exposure curves. Fit only on two older task banks."""
import json,math,hashlib,collections, pathlib,gzip
Q=pathlib.Path(__file__).resolve().parent
def cell(x,last,k):
    return (int(x>64)+int(x>512)+int(x>2048),int(last>64)+int(last>256)+int(last>768),int(k>1)+int(k>8)+int(k>24))
def key(c,n):
    return ','.join(map(str,(*c,n)))
def fit():
    files=['tasks.json','allocation/tasks.json','recovery_design/tasks.json','target27/page_test/tasks.json']
    records=[json.loads((Q.parent/f).read_bytes())for f in files]
    train=records[0]+records[1]
    for lookup in (lambda r:r[0],lambda r:str(r[1])):
        assert not set(map(lookup,train)) & set(map(lookup,records[2]+records[3]))
    # An output at position u carries value for every prefix reaching at least u.
    # A separate future-turn histogram excludes all tokens after context reset.
    store=collections.defaultdict(lambda:[0,[0]*48,[0]*49])
    for _,task in train:
        calls=[];ctx=0
        for i,(x,o) in enumerate(task):
            if ctx+x>9000 and i:ctx=0;x+=2000
            x=min(9000,x);o=min(3000,o)
            calls.append((x,o,ctx+x));ctx+=x+o
        for k,(x,o,p) in enumerate(calls):
            c=cell(x,calls[k-1][1] if k else 0,k)
            more=[]
            for x1,o1,p1 in calls[k+1:]:
                if p1==x1 or p1-p>=3072:break
                if x1<=2048:more.append((p1-p,p1-p+o1))
            for n in range(0,o,64):
                for cq in (c,(),c[:2],c[:1]):
                    z=store[key(cq,n)]
                    z[0]+=1;z[1][(o-1)//64]+=1
                    for lo,hi in more:
                        for u in range(lo//64,min(48,(hi+63)//64)):
                            z[2][u+1]+=min(hi,(u+1)*64)-max(lo,u*64)
    table={}
    for k,(cnt,hist,future) in store.items():
        if cnt<32 and ',' in k:continue
        val=[0.]*49;num=0
        for i in range(47,-1,-1):
            num+=hist[i];val[i]=val[i+1]+num*64/cnt
        for i in range(1,49):future[i]=future[i-1]+future[i]/cnt
        table[k]=[cnt,val,future]
    meta={f:hashlib.sha256((Q.parent/f).read_bytes()).hexdigest()for f in files}
    f=Q/'curves.gz';assert not f.exists()
    f.write_bytes(gzip.compress(json.dumps(dict(fingerprints=meta,N=len(train),turns=sum(len(t) for _,t in train),table=table)).encode(),mtime=0))
    print(len(table),len(train),sum(len(t)for _,t in train))
if __name__=='__main__':fit()
