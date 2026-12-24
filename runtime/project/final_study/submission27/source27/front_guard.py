"""A second prospectively separated attempt after failure of the first drain check."""
from ledger_probe import P,C,read,stage,base,v,small,mod,simulate,setup,sys,thin,traceback
from offer27 import repair
sys.path.insert(0,str(P/'guard'))
from guard_bank import fresh,heldout
def protect(j,mode):
    class Front(repair(j,'safe' if mode=='safe' else 'opportunity')):
        def permit_context(self,s,source,end):
            if not super().permit_context(s,source,end):return False
            if mode=='safe' or s.sb is not None:return True
            if self.admit_q:return False
            # Only use previous committed call outcomes. Never condition on this turn's length.
            if mode in ('healthy','isolate'):
                for k in range(s.k):
                    old=self.calls[self.index[s.id,k]]
                    if old[2]+old[4]>self.W['slo']:return False
            if mode in ('isolated','isolate')and source.ngen:return False
            return True
        def commit(self,s,h,end):
            if mode in ('isolated','isolate') and (h.ngen or self.queue(h)>1.e-9):return False
            return super().commit(s,h,end)
    return Front
def one(arg):
    j,kind,k,arms,tag=arg;f=P/'guard'/kind/f"{j['seed']}-{k}.gz"
    if f.exists():assert read(f)['tag']==tag;return
    dev=kind=='training'
    if dev:b,h=stage(j,'dev',k)
    else:
        old,_=fresh(j);b,_=thin(j,old,k)
        h=mod.refresh(j,[(g,t,None,m,u)for g,t,end,m,u in b[3]])
    r={};ref=None
    for mode in arms:
        out={}
        def explicit():
            cls=mod.make(j,'prior','online')if mode=='online' else protect(j,mode)
            return setup(cls,out)
        try:
            x,z=simulate(j,b,h,'base',mode,ref,explicit)
            if ref is None:ref=z
            x['audit']=out;r[mode]=x
        except Exception:
            print('FAIL',mode,k,j,traceback.format_exc(),flush=True);raise
    if dev and k==4:
        for m in ('online','safe'):
            a=read(P/'dev'/f"{j['seed']}.gz")['rows'][m]
            assert r[m]['detail']==a['detail']
    v.emit(f,dict(rows=r,tag=tag))
def run(kind,n):
    S=P/'guard'
    folder=S/kind;folder.mkdir(exist_ok=True)
    smallset=small(base.tasks('panel'));sel={(j['site'],j['day'])for j in smallset}
    files=['offer27.py','front_guard.py','ledger_probe.py','matrix.py','plan.json']
    if kind=='training':
        arms=['online','safe','queue','healthy','isolated','isolate'];jobs=smallset
    else:
        arms=['online',read(S/'selection.json')['choice']];jobs=[j for ph,j in heldout()]
        files+=['guard/'+x for x in ('guard_bank.py','split_guard.py','selection.json','holdout.json','issues.json','tasks.json','training/lock.json')]+['front_check.py']
    lock=folder/'lock.json'
    tasks=[(j,k)for j in jobs for k in ([4,8] if (j['site'],j['day'])in sel else [4])]
    v.stable(lock,dict(arms=arms,tasks=tasks,sources={k:v.digest(P/k) for k in files},
       scope='Only old development days at both original fixed loads for choosing. Prefer higher 50% T among schemes with no A,A_drain,D,all_D increase in both loads and higher T and pooled at 50%. If none, investigate the T leader with no A increase at 50% including drain for diagnosis; otherwise do not promote. First validation remains failed and is excluded. Final test on disjoint tasks and arrivals, same calendars. No resource changes. Acceptance requires no D/A regression in both windows at both levels.'))
    ids={(j['site'],j['day']):j['seed']for _,j in base.tasks('panel')}
    sizes={k:read(C/'extended'/f"{i}.gz")['rows']['online']['row']['turns']for k,i in ids.items()}
    tasks.sort(key=lambda x:-x[1]*sizes[x[0]['site'],x[0]['day']])
    tag=v.digest(lock)
    v.pool(one,[(j,kind,k,arms,tag)for j,k in tasks],n)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
