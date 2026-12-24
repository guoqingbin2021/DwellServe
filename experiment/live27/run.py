"""Local matched A40 live-failure probe. No network services or deployment actions."""
import os,sys,time,multiprocessing as mp,hashlib,json,statistics,struct,platform
from multiprocessing.connection import wait
from pathlib import Path
from plan import R,H,save,lock,sha
W=H.parents[2]/'work/weights/Qwen3-8B'
sys.path.insert(0,str(W.parents[1]/'vendor'))
sys.path.insert(0,str(H/'fuse27'))
clock=time.perf_counter
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',USE_TF='0',USE_FLAX='0')
def prompt(tok,n,seed):
    # Synthetic code-review text. The generation length is fixed by the fault script.
    code='Review this Python module. Explain the intent of the running calculations and suggest unit tests.\n'
    for i in range(n//20+12):
        v=(seed*61+i*107)%997
        code+=f'\ndef subtotal_{i}(items, tax={v}):\n    total = 0\n    for price in items:\n        total += (price * (1000 + tax)) // 1000\n    return total\n'
    ids=tok.encode(code,add_special_tokens=False).ids
    assert len(ids)>n
    return ids[:n]
def digest(x):return hashlib.sha256(struct.pack('<%dI'%len(x),*x)).hexdigest()
def receive(c,timeout=100):
    if not c.poll(timeout):raise TimeoutError('worker reply')
    return c.recv()
def boot(device,primary):
    global torch,sync
    from mixed import Merge,capture,torch,sync
    torch.manual_seed(7521)
    model=Merge(device);kv=model.empty(26000).zero_()
    graphs={(1,0):capture(model,kv,1,0)}
    if not primary:
        for b,m in [(1,124),(2,0),(2,124)]:graphs[b,m]=capture(model,kv,b,m)
    # Warm all relevant kernels before timing.
    v=torch.arange(2304,device=model.dev)
    model.run(v,kv,0,2304,1024);kv.zero_();sync()
    return model,kv,graphs
def seed_graph(graph,bases,pos,x):
    _,ids,location,offset,_=graph
    ids[:len(x)].copy_(torch.as_tensor(x,device=ids.device))
    location.copy_(torch.as_tensor(pos,device=ids.device))
    offset.copy_(torch.as_tensor(bases,device=ids.device))
def step(graph,b):
    g,ids,pos,off,z=graph
    g.replay();ids[:b].copy_(z.argmax(-1));pos[:b].add_(1)
    return ids[:b].tolist()
def greedy(net,bank,graph,seq,lo,end,off):
    out=net.run(seq,bank[:,:,off:],lo,end,1024)
    y=int(out.argmax().item())
    seed_graph(graph,[off],[end],[y])
    return y
def primary(pipe,device):
    net,kv,gs=boot(device,True);g=gs[1,0]
    j,prompt_ids=receive(pipe,180)
    n,c,x=j['n'],j['ctx'],j['x']
    seq=torch.tensor(prompt_ids,device=net.dev)
    # An uninterrupted reference outside the measured run. It is never used in dispatch.
    ref=[greedy(net,kv,g,seq,0,c,0)]
    for t in range(n+j['extra']-1):ref+=step(g,1)
    kv.zero_();net.run(seq,kv,0,c-x,1024);sync()
    pipe.send(('prepared',ref))
    signal=receive(pipe)
    assert signal=='go'
    start=clock()
    r=greedy(net,kv,g,seq,c-x,c,0)
    pipe.send((r,start,clock()))
    while True:
        value=step(g,1)[0]
        pipe.send((value,None,clock()))
def receiver(pipe,device):
    net,bank,gs=boot(device,False)
    pipe.send(dict(device=device,gpu=torch.cuda.get_device_name(device),pytorch=str(torch.__version__),
                   cuda=torch.version.cuda,bytes=torch.cuda.memory_allocated(),bank=bank.shape[2]))
    while True:
        msg=receive(pipe,450)
        if msg is None:break
        j,inputs=msg;b=j['b'];xs=j['fg']
        assert len(xs)==len(inputs)==b
        bases=[0,4864][:b];offset=11136
        assert all(x+3512<=v-u for x,u,v in zip(xs,bases,bases[1:]+[offset]))
        assert offset+j['ctx']+3512<=26000 and sum(x+3512 for x in xs)+j['ctx']+3512<=26000
        bank.zero_()
        data=[torch.tensor(seq,device=net.dev)for seq in inputs]
        for i,x in enumerate(xs):net.run(data[i],bank[:,:,bases[i]:],0,x-128,1024)
        sync()
        pipe.send('ready')
        assert receive(pipe,160)=='go'
        init=clock();ys=[];first=[]
        for i,x in enumerate(xs):
            z=net.run(data[i],bank[:,:,bases[i]:],x-128,x,1024)
            ys.append(int(z.argmax().item()));first.append(clock())
        live=[ys];stamp=[first[-1]]
        g=gs[b,0];gm=gs[b,124];m=124
        seed_graph(g,bases,xs,ys)
        log=torch.zeros(12288,dtype=torch.long,device=net.dev)
        modes=[];updates=[];work=[];acks=[];terms=[];ready=0;goal=0;at=0
        def foreground(mixed):
            nonlocal ready,at
            start=clock()
            if mixed:
                assert ready<goal
                seed_graph(gm,bases+[offset],[x+at for x in xs]+[ready],live[-1])
                # No uncommitted token can enter the prepared prefix.
                gm[1][b:].copy_(log[ready:ready+m])
                a=step(gm,b);ready=min(goal,ready+m)
            else:
                if modes and modes[-1]:
                    seed_graph(g,bases,[x+at for x in xs],live[-1])
                a=step(g,b)
            end=clock()
            live.append(a);stamp.append(end);modes.append(int(mixed));work.append(end-start);at+=1
            assert at<2800
            if mixed:
                acks.append([ready,end,at]);pipe.send(('ack',ready,end,at))
        while True:
            command=pipe.recv()if pipe.poll()else None
            if command is not None:
                if command[0]=='recover':break
                tag,target,ids=command
                assert tag=='offer' and target>goal and target==goal+len(ids) and target<=12000
                log[goal:target].copy_(torch.tensor(ids,device=net.dev))
                sync();goal=target;updates.append([target,clock()])
                continue
            foreground(ready<goal)
        arrival=clock()
        _,cut,confirmed,ids=command
        end=len(ids)
        assert 0<=confirmed<=ready<=end
        assert len(xs)<3 and sum(x+3512 for x in xs)+j['ctx']+3512<=26000
        # Acknowledged contiguous prefix as of injection only. Round down for fixed tiles.
        lo=confirmed//128*128
        seq=torch.tensor(ids,device=net.dev)
        sync();loaded=clock()
        segments=[]
        # Foreground streams keep serving between replay chunks. Charge the actual gap.
        for k in range(lo,end,1024):
            e=min(k+1024,end)
            t=clock();z=net.forward(seq,bank[:,:,offset:],k,e,e==end)
            if e==end:
                first_new=int(z.argmax().item())
                finished=clock()
                pipe.send(('token',first_new,finished))
            else:
                sync();finished=clock()
            segments.append([k,e,t,finished])
            if e<end:foreground(False)
        more=[first_new]
        # Decode reference and foreground together on the surviving GPU.
        seed_graph(g,bases,[x+at for x in xs],live[-1])
        foreground(False)
        for i in range(j['extra']-1):
            # Alternate the two real workloads. The same graph is reused for b=1.
            seed_graph(gs[1,0],[offset],[end+i],[more[-1]])
            more.extend(step(gs[1,0],1))
            seed_graph(g,bases,[x+at for x in xs],live[-1])
            foreground(False)
        sync()
        pipe.send(('done',dict(device=device,b=b,prefix=confirmed,at_cut=lo,processed=ready,goal=goal,
                 initial=init,first=first,arrived=arrival,loaded=loaded,segments=segments,
                 continuation=more,live=live,stamps=stamp,modes=modes,work=work,acks=acks,updates=updates,
                 peak=torch.cuda.max_memory_allocated(),end=end)))
    pipe.close()
def spawn(ctx,fn,device):
    p,c=ctx.Pipe()
    child=ctx.Process(target=fn,args=(c,device))
    child.start();c.close()
    return p,child
def trial(ctx,j,tok,peers):
    a,worker=spawn(ctx,primary,0)
    b=j['b'];c=j['ctx'];n=j['n']
    try:
        raw=prompt(tok,c,j['seed'])
        fronts=[prompt(tok,x,561931+j['seed']+i)for i,x in enumerate(j['fg'])]
        a.send((j,raw))
        for h in peers:peers[h].send((j,fronts))
        key,ref=receive(a,150);assert key=='prepared'
        for h in peers:assert receive(peers[h])=='ready'
        src=j['warm'];dst=j['cold']
        p=peers[src];q=peers[dst];p0=0;confirmed=0
        live=[];times=[];acked=[];offers=[]
        order=[src,dst]if j['id']%4<2 else[dst,src]
        t0=clock()
        for h in order:peers[h].send('go')
        issue=clock();a.send('go')
        tick=float('inf')
        while True:
            if clock()>t0+70:raise TimeoutError('primary decode')
            ready=wait([a,p],timeout=max(0,min(.1,tick-clock())))
            if p in ready:
                key,ack,emitted,idx=p.recv()
                assert key=='ack' and confirmed<ack<=p0
                confirmed=ack;acked.append([ack,clock(),emitted,idx])
            if a in ready:
                token,started,created=a.recv()
                received=clock()
                live.append(token);times.append([created,received])
                if len(live)==1:
                    primary_at=started;tick=received+j['tick']
                if len(live)==n:break
            if clock()>=tick:
                # Use only committed IDs. Never reveal the kill point to the backup.
                top=max(c,(c+len(live)-1)//128*128)
                if top>p0:
                    known=(raw+live)[p0:top]
                    sent=clock()
                    p.send(('offer',top,known))
                    offers.append([top,sent,clock(),len(known),len(live)])
                    p0=top
                tick+=1.
        cut=clock()
        assert worker.is_alive()
        worker.terminate()
        requested=clock()
        if not wait([worker.sentinel],timeout=50):raise TimeoutError('death detection')
        detected=clock()
        worker.join(5)
        assert worker.exitcode not in (0,None)
        dispatch={};log=raw+live
        for h in order:
            dispatch[h]=[clock()]
            peers[h].send(('recover',cut,confirmed if h==src else 0,log))
            dispatch[h].append(clock())
        active={conn:h for h,conn in peers.items()}
        arrivals={};out={};lateacks=[]
        while active:
            take=wait(list(active),timeout=75)
            if not take:raise TimeoutError('recovery')
            for conn in take:
                h=active[conn];r=conn.recv();now=clock()
                if r[0]=='ack':lateacks.append([r[1],now,r[2],r[3]])
                elif r[0]=='token':
                    arrivals[h]=[r[1],r[2],now]
                else:
                    assert r[0]=='done' and h in arrivals
                    out[h]=r[1];del active[conn]
        result=dict(job=j,seedhash=digest(raw),pid=worker.pid,exitcode=worker.exitcode,
            t0=t0,issue=issue,primary_at=primary_at,times=times,cut=cut,terminate=requested,detected=detected,
            confirm=confirmed,offers=offers,acks=acked,late=lateacks,order=order,
            log_hash=digest(log),matched_commit=live==ref[:n],expected=ref[n:],reference_hash=digest(ref))
        for kind,h in [('warm',src),('cold',dst)]:
            v=out[h];v.update(dispatch=dispatch[h],token=arrivals[h])
            v['correct']=v['continuation']==ref[n:] and v['token'][0]==v['continuation'][0] and result['matched_commit']
            v['cut_s']=v['token'][2]-cut
            v['pause_s']=times[0][1]-issue+v['cut_s']
            result[kind]=v
        u,v=out[src]['live'],out[dst]['live'];n0=min(len(u),len(v))
        result.update(shared=n0,fg_equal=u[:n0]==v[:n0])
        return result
    finally:
        if worker.is_alive():worker.terminate()
        worker.join(15);a.close();worker.close()
def run(folder,smoke):
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(W/'tokenizer.json'))
    ctx=mp.get_context('spawn')
    folder.mkdir(exist_ok=True)
    if smoke:
        j=next(v for v in __import__('plan').jobs()if v['id']==12)
        roster=[dict(j,id=-1,seed=500102,n=39,tick=.25,x=512)]
    else:roster=lock()['jobs']
    plan_tag='smoke'if smoke else sha(R/'plan.json')
    src={};ps=[]
    try:
        for h in (1,2):
            p,proc=spawn(ctx,receiver,h);src[h]=p;ps.append(proc)
        cards=[receive(p,150)for p in src.values()]
        info=dict(tag=plan_tag,tokenizer=sha(W/'tokenizer.json'),cards=cards,os=platform.platform(),python=platform.python_version())
        save(folder/'machine.json',info);print('ready',cards,flush=True)
        for j in roster:
            out=folder/f"{j['id']:03d}.json"
            if out.exists():
                assert json.loads(out.read_bytes())['job']==j
                continue
            mark=clock()
            result=trial(ctx,j,tokenizer,src);result['tag']=plan_tag
            save(out,result)
            print('pair',j['id'],j['b'],j['ctx'],j['n'],'ack',result['confirm'],
                  'ms',*[round(result[k]['pause_s']*1000,1)for k in ['warm','cold']],
                  'ok',result['warm']['correct'],result['cold']['correct'],result['fg_equal'],
                  'wall',round(clock()-mark,2),flush=True)
        for p in src.values():p.send(None)
        for proc in ps:proc.join(40);assert proc.exitcode==0
    finally:
        for p in src.values():p.close()
        for proc in ps:
            if proc.is_alive():proc.terminate()
            proc.join(10)
if __name__=='__main__':
    run(R/sys.argv[1],sys.argv[1].startswith('smoke'))
