from pathlib import Path
import sys,json,math,hashlib,gzip
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent
S=P.parent/'source27'
sys.path.insert(0,str(S))
from ledger_probe import read,stage,base,v,small,mod,simulate,setup,thin
from steady import solo
from notice import variant
from front_guard import protect
sys.path.insert(0,str(P))
from elastic import TURN,EXTRA,FULL,fits
def panel():return small(base.tasks('panel'))
def watch(parent,out):
    class Events(setup(parent,out)):
        def attach_group(self):
            super().attach_group()
            self.last_drop={};self.bump='';self.diag=[];self.kicks=Counter()
        def reserve(self,h,s,tok):
            old=self.bump
            self.bump='growth' if s.id in h.prim else ('arrival' if self.admitting is not None else ('remap' if s.id in self.incoming else 'recovery'))
            try:return super().reserve(h,s,tok)
            finally:self.bump=old
        def drop_sb(self,s):
            if s.sb is not None and s.k<len(s.calls):
                h=self.H[s.sb]
                cause='host_exit' if h.gone or not h.present else self.bump or sys._getframe(1).f_code.co_name
                self.last_drop[self.label(s,s.host)]=(cause,self.now)
                if self.scoring():self.kicks[cause]+=1
            return super().drop_sb(s)
        def session_lost(self,s,h):
            if self.scoring():
                key=self.label(s,h.id)
                last=self.last_drop.get(key)
                flag=last[0] if last and last[1]>=self.first_paid.get(key,math.inf) else 'not_seen'
                receiver=self.H[s.sb]if s.sb is not None else None
                self.diag.append([h.id,s.id,flag,len(receiver.prim) if receiver else -1,len(self.admit_q)])
            return super().session_lost(s,h)
        def summary(self,*args):
            z=super().summary(*args)
            out['evictions']=self.kicks
            out['notes']=self.diag
            return z
    return Events
def observed(j,k,mode,source='dev'):
    if source=='dev':return stage(j,'dev',k)
    from bank import fresh
    data,_=fresh(j);b,_=thin(j,data,k)
    return b,mod.refresh(j,[(g,t,None,m,u)for g,t,end,m,u in b[3]])
def execute(j,k,b,p,arms,make,track=True):
    rows={};ref=None
    for arm in arms:
        out={}
        def explicit():return watch(make(arm),out)
        y,z=simulate(j,b,p,'base',arm,ref,explicit)
        if ref is None:ref=z
        y['audit']=out;rows[arm]=y
    return rows
def audit(arg):
    j,k,arms,tag=arg;name=f"{j['seed']}-{k}.gz";f=P/'origin'/name
    if f.exists():assert read(f)['tag']==tag;return
    b,h=stage(j,'dev',k)
    def make(a):
        if a=='online':return mod.make(j,'prior','online')
        if a=='queue':return protect(j,'queue')
        return variant(j,a)
    rows=execute(j,k,b,h,arms,make)
    for a,t in rows.items():
        prior=S/('guard/training'if a in ('online','queue')else'notice')/name
        r=read(prior)['rows'][a]
        assert r['detail']==t['detail']and r['row']==t['row']
        assert t['audit']['totals']==r['audit']['totals']
    v.emit(f,dict(tag=tag,rows=rows))
def launch(folder,arms,work,n,files=(),jobs=None):
    q=P/folder;q.mkdir(exist_ok=True);l=q/'lock.json'
    jobs=jobs or [(j,k)for k in (8,4)for j in panel()]
    sources={k:v.digest(P/k)for k in ['driver.py','plan.json',*files]}
    v.stable(l,dict(tasks=jobs,arms=arms,sources=sources))
    tag=v.digest(l)
    jobs.sort(key=lambda u:-(S/'audit'/f"{u[0]['seed']}.gz").stat().st_size*u[1] if (S/'audit'/f"{u[0]['seed']}.gz").exists() else -u[1])
    v.pool(work,[(j,k,arms,tag)for j,k in jobs],n)
if __name__=='__main__':launch('origin',['online','queue','10','10early'],audit,int(sys.argv[1]))
