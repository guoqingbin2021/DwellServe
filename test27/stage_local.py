"""Construct the same fixed-tile engine tree in both environments."""
from pathlib import Path
import json,sys,os,shutil
Q=Path(__file__).resolve().parent;H=Q.parent
if not (H/'restart27').exists():H=H/'experiment'
t=Q/'engine';t.mkdir(exist_ok=True)
for name in ['restart27/fast.py','restart27/fixed_batch.py','restart27/broadcast.py','restart27/live.py','fuse27/kernel.py','fuse27/mixed.py','live27/plan.py']:
    a=(H/name).read_text(encoding='utf8')
    if name.endswith('/fast.py'):
        a=a.replace("P=Path(__file__).resolve().parent;D=P.parents[3];W=D/'work/weights/Qwen3-8B'","P=Path(__file__).resolve().parent;D=P.parent;W=Path(os.environ['DS_MODEL'])")
        a=a.replace('assert torch.cuda.mem_get_info(self.dev)[0]>30e9','assert torch.cuda.mem_get_info(self.dev)[0]>21.5e9\n        torch.cuda.set_per_process_memory_fraction(21.5e9 / torch.cuda.get_device_properties(self.dev).total_memory,self.dev)')
    (t/Path(name).name).write_text(a,encoding='utf8',newline='\n')
s=(H/'live27/run.py').read_text(encoding='utf8')
s=s[:s.index('def trial(')]
s=s.replace("W=H.parents[2]/'work/weights/Qwen3-8B'","W=Path(os.environ['DS_MODEL'])")
s=s.replace("model=Merge(device);kv=","model=Merge(device);torch.cuda.empty_cache();kv=")
s=s.replace("if mixed:\n                assert ready<goal", """if mixed and j['mode']=='serial':
                assert ready<goal
                z=min(goal,ready+1024)
                assert ready%128==0
                net.forward(log,bank[:,:,offset:],ready,z,False);sync();ready=z
                seed_graph(g,bases,[x+at for x in xs],live[-1])
                a=step(g,b)
            elif mixed:
                assert ready<goal""")
s=s.replace("initial=init,first=", "peak_reserved=torch.cuda.max_memory_reserved(),initial=init,first=")
s=s.replace("arrival=clock()","arrival=clock()\n        admitted=sum(x+3512 for x in xs)+j['ctx']+3512<=26000\n        assert admitted")
s=s.replace("dict(device=device,b=b,prefix=", "dict(admitted=admitted,device=device,b=b,prefix=")
(t/'workers.py').write_text(s,encoding='utf8',newline='\n')
