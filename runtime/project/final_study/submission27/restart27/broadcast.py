from fixed_batch import *
class Broadcast(Model):
    def forward(self,ids,kv,at,end,logits=True):
        # Only sealed blocks precede 'at'. The final partial block is rebuilt with masked padding.
        assert 0<=at<end<=12000 and at%128==0
        hi=(end+127)//128*128;sz=hi-at
        indices=ids[at:end]
        if hi>end:indices=torch.nn.functional.pad(indices,(0,hi-end))
        x=self.emb.index_select(0,indices)
        c=self.cos[at:hi];s=self.sin[at:hi]
        def rotate(q):
            u,v=q.chunk(2,-1)
            return q*c+torch.cat([-v,u],-1)*s
        for i,(ln,qkv,qn,kn,out,post,gate,down) in enumerate(self.layers):
            q,k,v=mat(rms(x,ln),qkv,64).view(sz,48,128).split([32,8,8],dim=1)
            q=rotate(rms(q,qn));k=rotate(rms(k,kn))
            kv[i,0,at:hi].copy_(k);kv[i,1,at:hi].copy_(v)
            y=gqa(q,kv[i,:,:hi])
            x=x+mat(y.reshape(sz,4096),out,128)
            u,v=mat(rms(x,post),gate,64).chunk(2,-1)
            x=x+mat(torch.nn.functional.silu(u)*v,down,128)
        if logits:return torch.mv(self.head,rms(x[end-at-1],self.final))

def check(card):
    torch.manual_seed(8132)
    m=Broadcast(card);a=m.empty();b=m.empty()
    x=torch.randint(50,59000,(12288,),device=m.dev)
    records=[]
    for n in (133,575,1043,2024,3962,7184,9812,11999):
        z=m.run(x,a,0,n,1024)
        for p in range(0,n,1024):y=Model.forward(m,x,b,p,min(p+1024,n),True)
        row=[n,equal(a,b,n),torch.equal(z.view(torch.uint8),y.view(torch.uint8))]
        print(row,flush=True);records.append(row)
        (P/'prefill_checks.json').write_text(json.dumps(records))
        if row[1] or not row[2]:return
    for p in (0,2048,4096,6144,8192,10240):
        for k in [128,256,384,512,768,1024,1152]:
            dt=[]
            for step in range(8):
                sync();st=time.perf_counter();m.forward(x,b,p,p+k);sync()
                dt.append(time.perf_counter()-st)
            rates.append([p,k,dt]);print(p,k,median(dt[1:]),flush=True)
            (P/'broadcast_rates.json').write_text(json.dumps(rates))
if __name__=='__main__':
    rates=[];check(int(sys.argv[1]))
