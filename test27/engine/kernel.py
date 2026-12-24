from pathlib import Path
import sys,os
Q=Path(__file__).resolve().parent
sys.path.insert(0,str(Q.parent/'restart27'))
from broadcast import Broadcast,gqa,mat,norm,rms,torch,sync,time,median,json,equal
from live import Graph
def attention(q,cache,steps,b,offs,lens):
    # One sequence per group of query heads. Only K,V are shared.
    query=q.view(-1,8,4,128).permute(2,0,1,3).contiguous().view(1,-1,8,128)
    keys,vals=cache.unbind()
    y=torch.ops.aten._efficient_attention_forward(query,keys[None],vals[None],None,steps,offs,b,12032,0.,2,False,seqlen_k=lens)[0]
    return y.reshape(4,-1,8,128).permute(1,2,0,3).reshape(-1,4096)
def test(dev):
    torch.cuda.set_device(dev);torch.manual_seed(127509)
    def rand(s):return torch.randn(s,device='cuda',dtype=torch.bfloat16)
    c=rand((2,26000,8,128));rows=[]
    for order in [(1,1,16),(1,20),(1,1,1,21),(1,1,30),(1,1,62),(1,1,126)]:
        t=torch.tensor([0,*order],device='cuda')
        q=rand((int(t.sum()),32,128))
        offs=torch.tensor([0,5000,12000,16000][:len(order)],device='cuda')
        for end in [321,2017,4059]:
            sizes=[end-i*19 for i in range(len(order))]
            cq=torch.tensor([0,*order*4],device='cuda').cumsum(0).int()
            ck=torch.cat((offs.repeat(4),torch.tensor([26000],device='cuda'))).int()
            lens=torch.tensor(sizes*4,device='cuda',dtype=torch.int32)
            x=attention(q,c,cq,max(order),ck,lens)
            gold=[];z=0
            for u,o,n in zip(offs.tolist(),order,sizes):
                e=(n+127)//128*128
                qr=rand((256,32,128));qr[n-e+256-o:n-e+256].copy_(q[z:z+o])
                gold.append(gqa(qr,c[:,u:u+e])[n-e+256-o:n-e+256])
                z+=o
            true=torch.cat(gold)
            rows.append([order,end,int((x.view(torch.int16)!=true.view(torch.int16)).sum()),float((x.float()-true.float()).abs().max())])
            print(rows[-1])
    (Q/'attn.json').write_text(json.dumps(rows))
if __name__=='__main__':test(int(sys.argv[1]))
