"""Original matched runs with an outcome-blind eligibility gate. No change to offered work."""
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
L=H.parent/'coverage_lab'/'reuse'/'pressure'
sys.path.insert(0,str(L))
from matched_pressure import *
from bank import stable
import hashlib
def gate(parent,seed,pc):
    class Eligible(parent):
        def attach_group(self):
            super().attach_group()
            self.membership={}
        def covered(self,s):
            if s.id not in self.membership:
                b=hashlib.sha256(('budget27/%s/%s'%(seed,s.id)).encode()).digest()
                self.membership[s.id]=int.from_bytes(b[:8],'big')*100<pc*2**64
            return self.membership[s.id]
        def price(self,s,p):
            if not self.covered(s):return float('inf')
            return super().price(s,p)
        def available(self,s):return self.covered(s)and super().available(s)
        def commit(self,s,h,p):
            assert self.covered(s)
            return super().commit(s,h,p)
    return Eligible
def item(cell):
    ph,j=cell;seed=j['seed']
    dest=H/'cost'/f'{seed}.json'
    if dest.exists():return
    b,p,ref=setup(j,ph)
    rows=[]
    for percent in [0,50,80,100]:
        for a in ['spread','keep']:
            if percent==100:x=getfile(path(ph,a,j))
            elif not percent and a=='keep':x=prev
            else:
                x,_=schedule(ph,j,a,b,p,ref,model,lambda m:gate(m,seed,percent))
                prev=x
            r=mm.row_for(x['row']['method'],x);r.update(phase=ph,arm=a,percent=percent,digest=x['row']['digest'],timing=x['row']['timing_digest'])
            if not percent:assert r['network']==0 and x['row']['total_work_h']==0 and not r['positive']
            rows.append(r)
    assert len({(k['digest'],k['timing'],k['N']) for k in rows})==1
    stable(dest,rows)
if __name__=='__main__':
    (H/'cost').mkdir(exist_ok=True)
    cells=jobs_for('all')
    stable(H/'fair-lock.json',dict(code=t.sha(H/'fair.py'),model=t.sha(L/'matched_pressure.py'),old=t.sha(L/'matched-plan.json'),jobs=[[ph,j['seed']] for ph,j in cells],levels=[0,50,80,100],scope='Match endpoints on both used panels. Nested per-session hash mask, protect only eligibles. Reuse 100% archived, identical no-protection at 0. Compare T at full Keep actual GPU, actual traffic, and both ceilings, using outcome-independent segment from adjacent duty levels, no extrapolation. All measured points, resource tradeoffs and D/A. Mixtures are in expectation, never a measured run.'))
    if 'one'in sys.argv:item(cells[0])
    else:pool(item,cells,20)

