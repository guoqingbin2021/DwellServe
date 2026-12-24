"""Timed CUDA execution. Prefix length is checked after every GPU operation."""
import os,sys,time,statistics,json,random
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='1')
sys.path.insert(0,'work/vendor')
import torch,numpy as np
from pathlib import Path
import transformers.utils.import_utils as iu
iu._torchvision_available=False
iu._librosa_available=False
from transformers import Qwen3ForCausalLM,DynamicCache
clock=time.perf_counter
class Device:
 def __init__(self,size,gpu):
  self.size=size;self.gpu=gpu
  self.dev=torch.device('cuda',gpu)
  torch.cuda.set_device(self.dev)
  torch.set_num_threads(1);torch.set_grad_enabled(False)
  self.net=Qwen3ForCausalLM.from_pretrained('work/weights/Qwen3-'+size,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':str(self.dev)}).eval()
  self.pool=torch.from_numpy(np.load('work/trace/agent.npy')).to(device=self.dev,dtype=torch.long)
  c=self.net.config;self.kvb=4*c.num_key_value_heads*c.num_hidden_layers*c.head_dim
  self.mem=torch.cuda.memory_allocated()/1e9
  self.caches={}
  for _ in range(4):self.prefill(0,0,512)
  self.caches.clear()
 def prefill(self,key,start,n,b=1,offset=0):
  x=self.pool[offset+start:offset+start+n].view(1,-1).expand(b,-1)
  if start==0:self.caches[key]=DynamicCache()
  cache=self.caches[key]
  assert cache.get_seq_length()==start,(key,start,cache.get_seq_length())
  t=clock()
  logits=self.net(x,past_key_values=cache,use_cache=True,logits_to_keep=1).logits
  tok=logits[0,-1].argmax()
  torch.cuda.synchronize()
  dt=clock()-t
  assert cache.get_seq_length()==start+n
  return dt,int(tok)
 def build(self,key,p,n,offset=0,chunk=1024,b=1):
  ds=[]
  while n>0:
   k=min(n,chunk)
   dt,tok=self.prefill(key,p,k,b,offset)
   ds.append(dt);n-=k;p+=k
  return ds,tok
 def profile(self,path):
  out=dict(model=self.size,gpu=self.gpu,device=torch.cuda.get_device_name(),torch=torch.__version__,kv_bytes_per_token=self.kvb,weights_gb=self.mem,gpu_mem_gb=torch.cuda.get_device_properties(self.dev).total_memory/1e9,prefill=[],decode=[])
  for b in [1,2,4]:
   for p in [0,1024,4096,8192,12288]:
    if p*b*self.kvb/1e9+self.mem>42:continue
    if p:self.build(0,0,p,b=b)
    vals=[self.prefill(0,p+i,1,b)[0] for i in range(14)]
    out['decode'].append(dict(B=b,c=p,sec=statistics.median(vals[2:]),raw=vals))
    self.caches.clear()
  for p in [0,1024,4096,8192,12288]:
   for n in [32,128,256,512,768,1024]:
    vals=[]
    if p:self.build(0,0,p)
    for _ in range(7):
     vals.append(self.prefill(0,p,n)[0])
     self.caches[0].crop(p)
    out['prefill'].append(dict(p=p,n=n,sec=statistics.median(vals),raw=vals))
    self.caches.clear()
   print(self.size,p,out['prefill'][-1]['sec'],flush=True)
  Path(path).write_text(json.dumps(out,indent=1,default=str))
if __name__=='__main__':
 if sys.argv[1]=='14B':
  while torch.cuda.mem_get_info(int(sys.argv[2]))[0]<42e9:time.sleep(5)
 d=Device(sys.argv[1],int(sys.argv[2]))
 d.profile('datasets/'+sys.argv[1]+'.json')


