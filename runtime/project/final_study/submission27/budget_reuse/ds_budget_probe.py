"""Development measurement only. Never modify the frozen package or its replay clock."""
from pathlib import Path
import sys,os
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import validation as v
import json,hashlib,datetime,gzip,csv
from collections import Counter
def rank(sim,s):
    src=sim.H[s.host]
    u=sim.p(src)
    qs=[sim.p(h) for h in sim.live.values() if h.present and not h.leaving and h.prim]
    return u, sum(x<u for x in qs)/max(1,len(qs)),sum(qs)/max(1,len(qs))
def wrap(cls):
    class Measure(cls):
        def attach_group(self):
            super().attach_group()
            self.raw=[];self.tag={}
        def commit(self,s,h,p):
            new=s.sb is None
            cost=self.price(s,p)
            val=super().commit(s,h,p)
            if val and self.scoring():
                if new:
                    q,r,avg=rank(self,s)
                    self.tag[s.id]=len(self.raw)
                    self.raw.append([q,r,avg,self.p(h),len(self.H[s.host].prim),len(h.prim),p,s.k,self.now,0,0,0,0,0,0,0])
                if s.id in self.tag:
                    line=self.raw[self.tag[s.id]]
                    line[9]+=cost;line[10]+=1
            return val
        def on_stream_send(self,sid,log):
            begin=self.billed_bytes
            val=super().on_stream_send(sid,log)
            if self.billed_bytes>begin and sid in self.tag:
                self.raw[self.tag[sid]][11]+=int(self.billed_bytes-begin)
            return val
        def session_lost(self,s,h):
            if self.scoring() and s.sb is not None and s.id in self.tag:
                line=self.raw[self.tag[s.id]]
                line[12]+=1;line[13]=s.sb_len;line[14]=h.id;line[15]=s.id
            return super().session_lost(s,h)
        def summary(self,*a):
            out=super().summary(*a);out['allocs']=self.raw
            return out
    return Measure
def run(cell):
    ph,j=cell;dest=ROOT/'probe'/f"{j['seed']}.gz"
    if dest.exists():return
    b,p,ref=v.setup(j,ph)
    x,z=v.schedule(ph,j,'spread',b,p,ref,v.model,wrap)
    archived=v.getfile(v.path(ph,'spread',j))
    assert x['events']==archived['events'] and x['losses']==archived['losses']
    assert all(x['row'][k]==archived['row'][k]for k in ('gpu','charged_network_gb','D','A','timing_digest'))
    loss={(e['host'],e['sid']):e for e in x['losses']}
    for q in z['allocs']:
        e=loss.get(tuple(q[-2:]),{}) if q[12] else {}
        q.extend([int(e.get(k,False)or 0)for k in ('within','promoted','usable')])
    v.emit(dest,dict(phase=ph,seed=j['seed'],allocs=z['allocs'],H=z['H'],R=z['R'],G=z['stream_work_h'],GB=z['charged_network_gb']))
if __name__=='__main__':
    (ROOT/'probe').mkdir(exist_ok=True)
    cells=v.jobs_for('dev')
    print(len(cells),flush=True)
    v.pool(run,cells,18)
