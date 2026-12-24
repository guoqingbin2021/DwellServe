"""Offline worker regression only. No new measurements or tuning."""
from resident import *
def main():
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(W/'tokenizer.json'))
    gold={i:json.loads((Q/f'reference/{i}.json').read_bytes()) for i in range(5)}
    history={}
    for i,g in gold.items():
        p,x=inputs(i,tok)
        history[i]=p+g['history']+x+g['output']
    ctx=mp.get_context('spawn')
    p,c=ctx.Pipe()
    proc=ctx.Process(target=worker,args=(c,2));proc.start();c.close()
    try:
        print(receive(p,180))
        for n,hid in [(16,0),(8,1),(20,0)]:
            v=json.loads(gzip.decompress((Q/f'dry01/{n:02d}.gz').read_bytes()))
            idx=[int(k)for k,h in v['initial'].items()if h==hid]
            p.send(dict(prime=idx,layout={i:length(i)-640+3512 for i in idx}))
            r=receive(p,120)
            assert all(digest(r[i]['ids'])==gold[i]['input']for i in idx)
            counts={i:0 for i in idx}
            for i,x in v['loss'].items():counts[int(i)]=x['n']
            wrong=0
            for _,end,rows in v['rounds']:
                h,layout,a,q,_=next(row for row in rows if row[0]==hid)
                tasks=[]
                for i in a:
                    pos=length(i)+counts[i]-1
                    tasks.append((i,pos,history[i][pos]))
                d=dict(layout={int(k):u for k,u in layout.items()},active=tasks)
                if q:d['task']=dict(q,ids=history[q['sid']][q['actual']:q['end']])
                p.send(d);u=receive(p,20)
                tokens=u['decoded']
                if u['first']is not None:tokens.append([q['sid'],u['first']])
                for k,y in tokens:
                    wrong+=int(y!=gold[k]['output'][counts[k]]);counts[k]+=1
            print('script',n,hid,'steps',counts,'mismatch',wrong)
        p.send(None);proc.join(20)
    finally:
        if proc.is_alive():proc.terminate();proc.join(10)
if __name__=='__main__':main()
