"""Graph-replayable single-position GQA. A single token bank of 26,000 slots, admission outside graph."""
from fixed_batch import *
class Graph(Packed):
    def compute(self,tokens,cache,positions,bases,width):
        batch=len(positions)
        x=self.emb.index_select(0,tokens)
        c=self.cos.index_select(0,positions);s=self.sin.index_select(0,positions)
        def rotate(q):
            u,v=q.chunk(2,-1)
            return q*c+torch.cat([-v,u],-1)*s
        def tile(x,w):
            return mat(torch.nn.functional.pad(x,(0,0,0,24-batch)),w,128)[:batch]
        cq=torch.arange(batch+1,device=self.dev,dtype=torch.int32)*4
        ck=torch.cat((bases.int(),torch.full((1,),cache.shape[2],dtype=torch.int32,device=self.dev)))
        lens=(positions+1).int()
        offsets=positions+bases
        for i,(ln,qkv,qn,kn,out,post,gate,down) in enumerate(self.layers):
            q,k,v=tile(norm(x,ln),qkv).view(batch,48,128).split([32,8,8],dim=1)
            q=rotate(rms(torch.nn.functional.pad(q,(0,0,0,0,0,128-batch)),qn)[:batch]);k=rotate(rms(torch.nn.functional.pad(k,(0,0,0,0,0,128-batch)),kn)[:batch])
            cache[i,0].index_copy_(0,offsets,k)
            cache[i,1].index_copy_(0,offsets,v)
            query=q.view(batch,8,4,128).transpose(1,2).reshape(1,batch*4,8,128)
            u=torch.ops.aten._efficient_attention_forward(query,cache[i,0][None],cache[i,1][None],None,cq,ck,4,width,0.,0,False,seqlen_k=lens)[0]
            y=u.view(batch,4,8,128).transpose(1,2).reshape(batch,4096)
            x=x+tile(y,out)
            u,v=tile(norm(x,post),gate).chunk(2,-1)
            x=x+tile(torch.nn.functional.silu(u)*v,down)
        return torch.stack([torch.mv(self.head,rms(z,self.final))for z in x])
