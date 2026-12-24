from fast import *
from statistics import median
def gqa(q,cache):
    rows=len(q)
    query=q.view(rows,8,4,128).permute(2,0,1,3)
    keys,vals=cache.unbind()
    y=torch.ops.aten._efficient_attention_forward(query,keys.expand(4,-1,-1,-1),vals.expand(4,-1,-1,-1),None,None,None,None,None,0.,2,False)[0]
    return y.permute(1,2,0,3).reshape(rows,4096)
def norm(x,w):
    if x.ndim==2:
        return rms(torch.nn.functional.pad(x,(0,0,0,128-len(x))),w)[:len(x)]
    return rms(x,w)
class Packed(Model):
    def step(self,tokens,caches,positions):
        # Multiple independent sessions share a single set of projection tiles.
        batch=len(caches)
        pos=torch.tensor(positions,device=self.dev)
        x=self.emb.index_select(0,tokens)
        c=self.cos.index_select(0,pos);s=self.sin.index_select(0,pos)
        def rotate(q):
            u,v=q.chunk(2,-1)
            return q*c+torch.cat([-v,u],-1)*s
        def tile(x,w):
            return mat(torch.nn.functional.pad(x,(0,0,0,24-batch)),w,128)[:batch]
        for i,(ln,qkv,qn,kn,out,post,gate,down) in enumerate(self.layers):
            q,k,v=tile(norm(x,ln),qkv).view(batch,48,128).split([32,8,8],dim=1)
            q=rotate(rms(q,qn));k=rotate(rms(k,kn))
            y=[]
            for j,p in enumerate(positions):
                cache=caches[j][i]
                cache[0,p].copy_(k[j]);cache[1,p].copy_(v[j])
                end=p//128*128+128
                query=q[j:j+1].expand(128,-1,-1)
                y.append(gqa(query,cache[:,:end])[p%128])
            x=x+tile(torch.stack(y),out)
            u,v=tile(norm(x,post),gate).chunk(2,-1)
            x=x+tile(torch.nn.functional.silu(u)*v,down)
        return torch.stack([torch.mv(self.head,rms(z,self.final)) for z in x])
def test(card):
    torch.manual_seed(31879)
    m=Packed(card)
    buf=[m.empty().zero_()for _ in range(3)];ref=m.empty()
    x=torch.randint(50,32000,(3,12288),device=m.dev)
    timings=[]
    for base in [128,2048,4096,6144,8192,10240]:
        for j in range(3):m.run(x[j],buf[j],0,base-2-j,1024)
        for b in range(1,4):
            positions=[base-2-j for j in range(b)]

            delta=[]
            for step in range(10):
                sync();t=time.perf_counter()
                z=m.step(torch.stack([x[j,p] for j,p in enumerate(positions)]),buf[:b],positions)
                sync();delta.append(time.perf_counter()-t)
                positions=[p+1 for p in positions]
            err=[]
            for j,p in enumerate(positions):
                r=m.run(x[j],ref,0,p,1024)
                err.append([equal(ref,buf[j],p),torch.equal(z[j].view(torch.uint8),r.view(torch.uint8))])
            print(base,b,median(delta[1:]),err,flush=True)
            timings.append([base,b,delta,err])
            (P/'fixed_batch.json').write_text(json.dumps(timings))
            
if __name__=='__main__':test(int(sys.argv[1]))
