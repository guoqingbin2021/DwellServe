from kernel import *
class Merge(Graph):
    def forward(self,*a,**kw):return Broadcast.forward(self,*a,**kw)
    def runmix(self,ids,bank,pos,bases,b,m):
        count=b+m
        offset=torch.arange(m,device=self.dev)
        positions=torch.cat([pos[:b],pos[b:]+offset])
        sinks=torch.cat([bases[:b],bases[b:].expand(m)])+positions
        cq=torch.tensor([0,*([1]*b+[m])*4],device='cpu',dtype=torch.int32) if False else None
        order=torch.cat([torch.ones(b,device=self.dev),torch.full((1,),m,device=self.dev)])
        sizes=pos+order.long()
        cq=torch.nn.functional.pad(order.repeat(4).cumsum(0).int(),(1,0))
        ck=torch.cat([bases.repeat(4).int(),torch.full((1,),26000,dtype=torch.int32,device=self.dev)])
        lens=sizes.repeat(4).int()
        c=self.cos.index_select(0,positions);s=self.sin.index_select(0,positions)
        x=self.emb.index_select(0,ids)
        def rot(q):
            u,v=q.chunk(2,-1)
            return q*c+torch.cat([-v,u],-1)*s
        def proj(x,w,j):
            target=24 if count<=24 else ([64,96,96,96][j]if count<=64 else [256,128,128,128][j])
            if target==count:return (x@w.T)
            return (torch.nn.functional.pad(x,(0,0,0,target-count))@w.T)[:count]
        for i,(ln,qkv,qn,kn,out,post,gate,down) in enumerate(self.layers):
            q,k,v=proj(norm(x,ln),qkv,0).view(count,48,128).split([32,8,8],dim=1)
            q=rot(rms(torch.nn.functional.pad(q,(0,0,0,0,0,128-count)),qn)[:count])
            k=rot(rms(torch.nn.functional.pad(k,(0,0,0,0,0,128-count)),kn)[:count])
            bank[i,0].index_copy_(0,sinks,k);bank[i,1].index_copy_(0,sinks,v)
            y=attention(q,bank[i],cq,m,ck,lens)
            x=x+proj(y,out,1)
            u,v=proj(norm(x,post),gate,2).chunk(2,-1)
            x=x+proj(torch.nn.functional.silu(u)*v,down,3)
        return torch.stack([torch.mv(self.head,rms(x[k],self.final))for k in range(b)])
def capture(net,bank,b,m):
    bases=torch.tensor([0,5000,12000,16000][:b+int(m>0)],device=net.dev)
    pos=torch.full_like(bases,129)
    ids=torch.full((b+m,),523,device=net.dev)
    def step():return net.runmix(ids,bank,pos,bases,b,m) if m else net.compute(ids,bank,pos,bases,12032)
    for _ in range(3):step()
    sync();g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):out=step()
    sync();return g,ids,pos,bases,out
def layout(lens):
    layout=[];used=0
    for n in lens:layout.append(used);used+=(n+256+127)//128*128
    assert used<=26000
    return layout
def check(net,bank,ref,g,b,m,starts):
    graph,ids,pos,bases,out=g
    offsets=layout(starts);pos.copy_(torch.tensor(starts));bases.copy_(torch.tensor(offsets))
    x=torch.randint(31,99211,(len(starts),12288),device=net.dev)
    for k,(o,n)in enumerate(zip(offsets,starts)):
        if n:net.run(x[k],bank[:,:,o:],0,n,1024)
    ix=torch.arange(b,device=net.dev)
    ids[:b].copy_(x[ix,pos[:b]])
    if m:ids[b:].copy_(x[b,starts[-1]:starts[-1]+m])
    graph.replay();sync()
    records=[]
    for k,(o,n)in enumerate(zip(offsets,starts)):
        end=n+(1 if k<b else m)
        y=net.run(x[k],ref,0,end,1024)
        bad=equal(bank[:,:,o:],ref,end)
        if k<b:ok=torch.equal(out[k].view(torch.int16),y.view(torch.int16))
        else:ok=None
        records.append([bad,ok])
    return records
def bench(dev):
    torch.manual_seed(4381)
    net=Merge(dev);bank=net.empty(26000).zero_();ref=net.empty()
    path=Q/'micro.json';assert not path.exists()
    rows=[]
    for b in [2,1]:
        sel=(0,20,60,124)
        graphs={m:capture(net,bank,b,m)for m in sel}
        for p in (512,4096,8192):
            starts=[2117,4711][:b]+[p-9]
            tests={};times={m:[]for m in sel}
            for m in sel:
                trial=check(net,bank,ref,graphs[m],b,m,starts if m else starts[:b])
                tests[m]=trial;print('verify',b,p,m,trial,flush=True)
            for step in range(19):
                for m in (sel if step%2==0 else sel[::-1]):
                    g,ids,pos,bases,out=graphs[m]
                    sync();start=time.perf_counter();g.replay();ids[:b].copy_(out.argmax(-1));sync();times[m].append(time.perf_counter()-start)
            print('ms',b,p,{m:round(median(y[3:])*1000,3)for m,y in times.items()},flush=True)
            rows.append(dict(b=b,p=p,times=times,checks=tests))
            path.write_text(json.dumps(rows))
if __name__=='__main__':bench(int(sys.argv[1]))
