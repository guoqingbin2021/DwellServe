"""Cross-process A40 cut and replay. Synthetic token stream, two GPU workers, one local ID journal.
A cut stops each input stream, the final one closes the primary process. No network emulator."""
import sys,os,multiprocessing as mp,hashlib,platform,time,json,random
from pathlib import Path
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'fuse27'))
from mixed import Merge,capture,layout,torch,equal,sync
def greedy(net,graph,bank,seq,at,n,offset=0):
    g,ids,pos,bases,logits=graph
    v=net.run(seq,bank[:,:,offset:],at,n,1024)
    y=int(v.argmax().item())
    ids.fill_(y);pos.fill_(n);bases.fill_(offset)
    return y
def follow(graph,k):
    g,ids,pos,bases,logits=graph
    a=[]
    for j in range(k):
        g.replay();ids.copy_(logits.argmax(-1));pos.add_(1)
        a.append(int(ids.item()))
    return a
def primary(pipe,jobs):
    torch.manual_seed(603181)
    net=Merge(1);kv=net.empty(26000).zero_()
    graph=capture(net,kv,1,0);pipe.send('ready')
    for index,(b,steps,gap) in enumerate(jobs):
        n=steps*124+gap-32
        tokens=torch.randint(31,85000,(n,),generator=torch.Generator().manual_seed(240010+index))
        pipe.send(tokens[:steps*124].tolist())
        start=time.perf_counter()
        first=greedy(net,graph,kv,tokens.to(net.dev),0,n);tt=time.perf_counter()-start
        live=[first]+follow(graph,31)
        pipe.send((tokens[steps*124:].tolist()+live,tt))
        # The reference suffix is for the verifier only. It is never delivered to the destination.
        pipe.send(follow(graph,8))
        assert pipe.recv()=='closed'
    pipe.close()
def receiver(pipe,jobs):
    torch.manual_seed(17133)
    net=Merge(2);kv=net.empty(26000).zero_();ref=net.empty(26000).zero_()
    funcs={(b,m):capture(net,kv,b,m) for b in (1,2)for m in (0,124)}
    cg=capture(net,ref,1,0)
    fg=torch.randint(50,85000,(2,6200),device=net.dev)
    pipe.send('ready')
    for idx,(b,steps,gap)in enumerate(jobs):
        head=pipe.recv();end=len(head);assert end==124*steps
        starts=[2117,4711][:b];bases=layout(starts+[end+gap])
        for i,x in enumerate(starts):net.run(fg[i],kv[:,:,bases[i]:],0,x,1024)
        output={}
        def timed(m):
            g,ids,pos,off,z=funcs[b,m]
            off.copy_(torch.tensor(bases if m else bases[:b]))
            pos.copy_(torch.tensor(starts+[0]if m else starts))
            ids[:b].copy_(fg[torch.arange(b,device=net.dev),pos[:b]])
            result=torch.empty(steps,b,device=net.dev,dtype=torch.long)
            sync();before=time.perf_counter()
            for s in range(steps):
                if m:ids[b:].copy_(prefix[s*m:s*m+m])
                g.replay();pos[:b].add_(1)
                if m:pos[b].add_(m)
                ids[:b].copy_(z.argmax(-1));result[s].copy_(ids[:b])
            sync()
            return time.perf_counter()-before,result
        prefix=torch.tensor(head,device=net.dev)
        for m in ((0,124)if idx%2==0 else(124,0)):output[m]=timed(m)
        old,x=output[0];both,y=output[124]
        n=end+gap;o=bases[-1]
        check=torch.equal(x,y)
        pipe.send('ready_to_cut')
        remain=pipe.recv()
        assert len(remain)==gap
        # The full ID log is already on the local coordinator. Include the user-space
        # release message, ID transfer and host-to-device copy in the external clock.
        durations={};traces={}
        for cold in ((False,True) if idx%2==0 else (True,False)):
            pipe.send(('awaiting',cold))
            cmd=pipe.recv()
            assert cmd=='cut'
            sync();before=time.perf_counter()
            ids=torch.tensor(head+remain,device=net.dev)
            g=cg if cold else funcs[1,0]
            first=greedy(net,g,ref if cold else kv,ids,0 if cold else end//128*128,n,0 if cold else o)
            durations[cold]=time.perf_counter()-before
            pipe.send(first)
            traces[cold]=[first]+follow(g,7)
        bad=equal(kv[:,:,o:],ref,n+7)
        pipe.send(dict(b=b,steps=steps,prefix=end,gap=gap,fg_s=old,mixed_s=both,same_fg=check,
                     warm_s=durations[False],cold_s=durations[True],layers=bad,warm=traces[False],cold=traces[True],
                     peak=torch.cuda.max_memory_allocated()))
    pipe.close()
def main():
    target=OUT/'device'
    target.mkdir(exist_ok=True)
    path=target/'pairs.jsonl'
    assert not path.exists()
    jobs=[(b,s,g)for b in (1,2)for s in (17,34,67)for g in (128,512,1536)]
    random.Random(3786).shuffle(jobs)
    (target/'plan.json').write_text(json.dumps(dict(jobs=jobs,torch=str(torch.__version__),cuda=torch.version.cuda,os=platform.system(),python=platform.python_version(),gpu=[torch.cuda.get_device_name(i)for i in [1,2]])))
    ctx=mp.get_context('spawn')
    a,pa=ctx.Pipe();b,pb=ctx.Pipe()
    processes=[ctx.Process(target=func,args=(addr,jobs))for func,addr in [(primary,pa),(receiver,pb)]]
    try:
        for t in processes:t.start()
        pa.close();pb.close()
        assert a.recv()==b.recv()=='ready'
        for index,q in enumerate(jobs):
            head=a.recv();b.send(head)
            tail,tt=a.recv();reference=a.recv()
            assert b.recv()=='ready_to_cut'
            a.send('closed')
            if index==len(jobs)-1:
                processes[0].join(60);assert processes[0].exitcode==0
            b.send(tail)
            external={}
            for _ in range(2):
                _,cold=b.recv()
                before=time.perf_counter();b.send('cut');token=b.recv()
                external['cold' if cold else 'warm']=time.perf_counter()-before
            v=b.recv()
            v.update(index=index,primary_ttft=tt,external=external,
                    warm_match=v.pop('warm')==reference,cold_match=v.pop('cold')==reference)
            print(index,v,flush=True)
            with path.open('a')as f:f.write(json.dumps(v)+'\n')
        for t in processes:t.join(60);assert t.exitcode==0
    finally:
        for t in processes:
            if t.is_alive():t.terminate();t.join()
if __name__=='__main__':main()
