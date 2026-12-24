"""Fixed-snapshot replay of residual service on one A40. No predictions or rescheduling."""
from net import *
import csv,random
SRC=HERE/'prior.csv'
def cases():
    with SRC.open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    assert len(rows)==442
    random.Random(124927).shuffle(rows)
    return rows
def run(folder):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(W/'tokenizer.json'))
    net,bank,gs=boot(2,False)
    from workers import torch,sync
    jobs=cases()
    folder.mkdir(exist_ok=True)
    save(folder/'metadata.json',dict(source=sha(SRC),code=sha(Path(__file__)),gpu=torch.cuda.get_device_name(2),torch=str(torch.__version__),
        cuda=torch.version.cuda,loop='foreground between 1024-position calls, claims reserved, no queue or network'))
    for i,j in enumerate(jobs):
        if 'smoke' in folder.name and i>12:break
        dest=folder/('%03d.json'%i)
        if dest.exists():assert json.loads(dest.read_bytes())['job']==j;continue
        def n(k):return int(float(j[k]))
        offset=26000-n('slot_free');need=n('claim');end=n('context')+n('age')
        b=n('active_streams');prior=n('boundary_ack')
        assert 128<=prior<end<=12000 and 0<=b<=2 and need>=end+8
        assert (offset+need<=26000)==bool(n('space'))
        if offset+need>26000:
            save(dest,dict(job=j,admit=False));continue
        bases=[0,4864][:b];xs=[1280,2560][:b]
        assert all(x+3512<=v-u for x,u,v in zip(xs,bases,bases[1:]+[offset]))
        assert prior+n('remaining')==end and prior==n('last_ack')//128*128
        seed=8213000+i
        raw=prompt(tok,end,seed)
        fg=[torch.tensor(prompt(tok,x,seed+500+k),device=net.dev)for k,x in enumerate(xs)]
        start=clock()
        def measure(lo):
            bank.zero_()
            seq=torch.tensor(raw,device=net.dev)
            if lo:net.run(seq,bank[:,:,offset:],0,n('last_ack'),1024)
            fronts=[]
            for at,x,d in zip(bases,xs,fg):
                z=net.run(d,bank[:,:,at:],0,x,1024);fronts.append(int(z.argmax().item()))
            if b:seed_graph(gs[b,0],bases,xs,fronts)
            sync();t=clock()
            # Time device service, including all intervening decodes. IDs resident on device.
            f=[]
            for pos in range(lo,end,1024):
                e=min(end,pos+1024)
                z=net.forward(seq,bank[:,:,offset:],pos,e,e==end)
                if e==end:
                    y=int(z.argmax().item());finish=clock()
                else:
                    sync()
                    if b:f.append(step(gs[b,0],b))
            ref=[y]
            seed_graph(gs[1,0],[offset],[end],ref)
            for k in range(7):ref.extend(step(gs[1,0],1))
            return dict(service=finish-t,next8=ref,steps=f)
        order=['cold','retained'] if i%2 else ['retained','cold']
        measured={mode:measure(prior if mode=='retained'else 0)for mode in order}
        c=measured['cold'];w=measured['retained'];q=min(len(c['steps']),len(w['steps']))
        meta=dict(job=j,admit=True,order=order,seed=seed,digest=digest(raw),match=c['next8']==w['next8'],shared=q,
            fg_match=c['steps'][:q]==w['steps'][:q],**measured)
        save(dest,meta)
        print(i,j['policy'],round(clock()-start,2),round(w['service'],3),round(c['service'],3),meta['match'],flush=True)
if __name__=='__main__':run(HERE/sys.argv[1])
