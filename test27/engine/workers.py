"""Local matched A40 live-failure probe. No network services or deployment actions."""
import os,sys,time,multiprocessing as mp,hashlib,json,statistics,struct,platform
from multiprocessing.connection import wait
from pathlib import Path
from plan import R,H,save,lock,sha
W=Path(os.environ['DS_MODEL'])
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
    model=Merge(device);torch.cuda.empty_cache();kv=model.empty(26000).zero_()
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
            if mixed and j['mode']=='serial':
                assert ready<goal
                z=min(goal,ready+1024)
                assert ready%128==0
                net.forward(log,bank[:,:,offset:],ready,z,False);sync();ready=z
                seed_graph(g,bases,[x+at for x in xs],live[-1])
                a=step(g,b)
            elif mixed:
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
        admitted=sum(x+3512 for x in xs)+j['ctx']+3512<=26000
        assert admitted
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
        pipe.send(('done',dict(admitted=admitted,device=device,b=b,prefix=confirmed,at_cut=lo,processed=ready,goal=goal,
                 peak_reserved=torch.cuda.max_memory_reserved(),initial=init,first=first,arrived=arrival,loaded=loaded,segments=segments,
                 continuation=more,live=live,stamps=stamp,modes=modes,work=work,acks=acks,updates=updates,
                 peak=torch.cuda.max_memory_allocated(),end=end)))
    pipe.close()
def spawn(ctx,fn,device):
    p,c=ctx.Pipe()
    child=ctx.Process(target=fn,args=(c,device))
    child.start();c.close()
    return p,child
