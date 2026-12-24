"""Equal useful work, paired foreground, no peeking at failure outcomes."""
from pathlib import Path
import os,sys,time,json,hashlib,statistics,random
Q=Path(__file__).resolve().parent
T=Q.parent/'test27'
sys.path.insert(0,str(T))
import net
from workers import boot,step,seed_graph,greedy,digest,prompt,W
from plan import save,sha
modes=['idle','s128','s256','s512','s1024','mixed']
def jobs():
    for r in range(6):
        for b in ((1,2) if r%2==0 else (2,1)):
            for mode in modes[r:]+modes[:r]:yield r,b,mode
def main(dst):
    dst.mkdir(exist_ok=True)
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(W/'tokenizer.json'))
    model,bank,gs=boot(2,False)
    from mixed import torch,sync
    clock=time.perf_counter
    save(dst/'design.json',dict(code=sha(Path(__file__)),engine=sha(T/'engine/workers.py'),protocol=sha(Q/'protocol.json'),jobs=list(jobs()),gpu=torch.cuda.get_device_name(),torch=torch.__version__))
    events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))for _ in range(160)]
    for a,z in events:a.record();z.record()
    sync()
    for r,b,mode in jobs():
        path=dst/f'{r}-{b}-{mode}.json'
        if path.exists():continue
        xs=[1280,2560][:b];bases=[0,4864][:b];off=11136
        bank.zero_()
        raw=prompt(tok,4096,726100+r)
        seq=torch.as_tensor(raw,device=model.dev)
        fg=[torch.as_tensor(prompt(tok,x,820600+17*r+i),device=model.dev)for i,x in enumerate(xs)]
        ys=[int(model.run(f,bank[:,:,k:],0,x,1024).argmax().item())for f,k,x in zip(fg,bases,xs)]
        g=gs[b,0];gm=gs[b,124]
        seed_graph(g,bases,xs,ys)
        at=0;z=0;stamps=[];calls=[];live=[];gaps=[];prev=False
        size=0 if mode=='idle' else (124 if mode=='mixed'else int(mode[1:]))
        sync();start=last=clock()
        for i,(a,c) in enumerate(events):
            a.record()
            extra=size and at<3968
            if extra:
                z=min(3968,at+size)
                if size==124:
                    seed_graph(gm,bases+[off],[x+i for x in xs]+[at],ys)
                    gm[1][b:].copy_(seq[at:z]);ys=step(gm,b)
                else:
                    model.forward(seq,bank[:,:,off:],at,z,False)
                    sync();seed_graph(g,bases,[x+i for x in xs],ys);ys=step(g,b)
                calls.append([i,at,z]);at=z
            else:
                if prev:seed_graph(g,bases,[x+i for x in xs],ys)
                ys=step(g,b)
            c.record();now=clock()
            live.append(ys);gaps.append(now-last);last=now;prev=extra
        sync();end=clock()
        assert at==(3968 if size else 0)
        times=[a.elapsed_time(c)*.001 for a,c in events]
        more=[greedy(model,bank,gs[1,0],seq,at,4096,off)]
        for _ in range(7):more.extend(step(gs[1,0],1))
        save(path,dict(mode=mode,b=b,r=r,work=at,wall=end-start,events=times,steps=live,launches=calls,ref8=more,raw=digest(raw),gaps=gaps))
        print(r,b,mode,at,round(end-start,3),flush=True)
    records=[json.loads((dst/f'{r}-{b}-{mode}.json').read_bytes())for r,b,mode in jobs()]
    controls={(x['r'],x['b']):x for x in records if x['mode']=='idle'}
    rates={}
    for b in (1,2):
        for key in modes[1:]:
            sub=[x for x in records if x['mode']==key and x['b']==b]
            dif=[x['wall']-controls[x['r'],b]['wall'] for x in sub]
            rates[str(b)+'-'+key]=max(.000001,statistics.median(dif)/3968)
    save(dst/'rates.json',rates)
    print('Matched',sum(x['ref8']==controls[x['r'],x['b']]['ref8'] for x in records),sum(x['steps']==controls[x['r'],x['b']]['steps'] for x in records),'of',len(records))
if __name__=='__main__':main(Q/sys.argv[1])
