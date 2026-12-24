"""Interleaved real A40 decode of identical autoregressive prompts and one full standby build.
The timing pairs are never used to recalibrate or rerank policies."""
from mixed import *
def run(card):
    torch.manual_seed(457123)
    net=Merge(card);bank=net.empty(26000).zero_();ref=net.empty()
    name=Q/'fullcost.json'
    assert not name.exists()
    rows=[]
    for b in (1,2):
        graphs={w:capture(net,bank,b,w) for w in (0,124)}
        starts=[2117,4711][:b];offs=layout(starts+[8400])
        tokens=torch.randint(25,85111,(b+1,12288),device=net.dev)
        for i,p in enumerate(starts):net.run(tokens[i],bank[:,:,offs[i]:],0,p,1024)
        for w,(g,ids,pos,bases,out) in graphs.items():
            bases.copy_(torch.tensor(offs if w else offs[:b]))
        def simulate(w,reps):
            g,ids,pos,bases,out=graphs[w];gen=torch.empty((reps,b),device=net.dev,dtype=torch.long)
            pos.copy_(torch.tensor(starts+[0] if w else starts))
            ids[:b].copy_(tokens[torch.arange(b,device=net.dev),pos[:b]])
            sync();begin=time.perf_counter()
            for step in range(reps):
                if w:ids[b:].copy_(tokens[b,w*step:w*(step+1)])
                g.replay()
                pos[:b].add_(1)
                if w:pos[b].add_(w)
                ids[:b].copy_(out.argmax(-1));gen[step].copy_(ids[:b])
            sync();elapsed=time.perf_counter()-begin
            return elapsed,gen,out.clone()
        for w in graphs:simulate(w,6)
        for steps in (17,34,67):
            end=steps*124
            checks=[];pairs=[]
            for trial in range(3):
                vals={w:simulate(w,steps)for w in ([0,124]if trial%2==0 else [124,0])}
                a,old,base=vals[0];z,new,mix=vals[124]
                assert torch.equal(old,new)and torch.equal(base.view(torch.uint8),mix.view(torch.uint8))
                sync();begin=time.perf_counter()
                net.run(tokens[b],ref,0,end,1024);sync();solo=time.perf_counter()-begin
                assert not equal(bank[:,:,offs[b]:],ref,end)
                checks.append([bool(torch.equal(old,new)),bool(torch.equal(base.view(torch.int16),mix.view(torch.int16))),True])
                pairs.append([a,z,solo])
            print('pair',b,steps,end,checks,pairs,flush=True)
            rows.append(dict(device=card,b=b,steps=steps,positions=end,checks=checks,times=pairs));name.write_text(json.dumps(rows))
if __name__=='__main__':run(int(sys.argv[1]))
