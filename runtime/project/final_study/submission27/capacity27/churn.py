"""Resource sweeps. Preserve event ordering and service, change the actual limits in the original engine."""
from steady import P,O,plan,mod,base,v,t,thin,small,stats,sys,json,math
from unittest.mock import patch
import traceback
import strict2
from collections import Counter
from capacity_choice import read
arms=['online','off','epoch','depth','joint','jointdepth']
def simulate(j,b,h,grid,arm,ref=None,custom=None):
    mem,work,speed,mw,mb=plan['grid'][grid]
    cap=(mw*base.CAP[0],mb*base.CAP[1])
    def create(*a):
        cls=(custom() if custom else mod.make(j,'prior',arm if arm!='off' else 'online'))
        class Meter(cls):
            def price(self,s,end):
                if arm=='off':return math.inf
                return super().price(s,end)
            def summary(self,job,method,mm,ww,*args):
                assert self.P['limit']==mem/100 and self.W['work_frac']==work/100 and self.speed==speed
                z=super().summary(job,method,mem,work,*args)
                z['meas']=stats(self)
                return z
        return base.trace(Meter)
    with patch.dict(t.GRID,{'m20':(mem,work,speed)}),patch.object(strict2,'CAP',cap):
        x,z=v.execute(j,100,'m20','capacity_'+arm,b,h,create,ref)
    r=x['row'];m=z['meas'];u=z['quota']
    assert m['peak']==r['peak']<=26000 and m['N']==r['N']==m['completed']==len(b[7])
    assert u['gpu_us']<=r['N']*cap[0] and u['wire_bytes']<=r['N']*cap[1]
    assert m['turns']==z['audit_extra']['turns']
    if arm=='off':assert u['gpu_us']==u['wire_bytes']==0
    ex=z['for_bound']
    assert sum(len(y['loss'])for y in ex)==r['loss'] and sum(sum(d['within']for d in y['loss'])for y in ex)==r['within']
    assert all(k['within']==(k['ttft']+k['stall']<=1) for y in ex for k in y['loss'])
    assert m['A_drain']==z['policy']['all_A']
    row={k:r[k]for k in 'D A E exposed_exits onsite within loss gen mean_mem'.split()}
    row.update(m);row.update(u)
    row.update(seed=j['seed'],site=j['site'],day=j['day'],grid=grid,arm=arm,digest=b[-1],timing=z['timing_digest'],
               H=z['H'],R=z['R'],pack=z['stream_work_h'],network=z['charged_network_gb'],all_D=z['policy']['all_D'],
               partial=z['oracle_preparations'][1],preps=z['oracle_preparations'][0],gen_ok=sum(d['within']for y in ex for d in y['loss']if d['kind']=='gen'))
    assert (row['H']+row['pack'])*3.6e9<=u['gpu_us']+1
    return dict(row=row,detail=ex),z
def prep(j,k):
    orig,_=mod.fresh(j)
    b,idx=thin(j,orig,k)
    h=mod.refresh(j,[(g,t,None,m,u) for g,t,end,m,u in b[3]])
    return b,h
def one(args):
    j,folder,tag,k,gs=args
    f=P/folder/(str(j['seed'])+'.gz')
    if f.exists():assert v.getfile(f)['tag']==tag;return
    b,h=prep(j,k)
    rows={};ref=None
    for g in gs:
        rows[g]={}
        for arm in arms:
            try:
                x,z=simulate(j,b,h,g,arm,ref)
                if ref is None:ref=z
                rows[g][arm]=x
                if k==8 and g=='base'and arm!='off':
                    y=read(O/'full'/f.name)['rows'][arm]
                    assert x['detail']==y['detail'] and all(y['row'][key]==x['row'][key]for key in ('D','A','N','gpu_us','wire_bytes','loss'))
            except Exception:
                print('FAIL',j,g,arm,traceback.format_exc(),flush=True);raise
    v.emit(f,dict(tag=tag,rows=rows))
def lock(folder,js,k,gs,extra=()):
    q=P/folder;q.mkdir(exist_ok=True)
    files=['steady.py','protocol.json','churn.py']+list(extra)
    v.stable(q/'lock.json',dict(jobs=js,k=k,grid=gs,arms=arms,sources={f:v.digest(P/f)for f in files},external=v.files(),upstream=read(O/'full'/'lock.json')['prior'],oracle={f:v.digest(O/f)for f in ['run.py','offline.py','supply.py']}))
    return v.digest(q/'lock.json')
def run(folder,n):
    js=small(base.tasks('panel'));gs=list(plan['grid'])
    if folder.startswith('parity'):k=8;js=js[:1];gs=['base','m30','c06','b200','both4','high']
    elif folder.startswith('mini'):k=1;js=js[::12];gs=['base','high']
    else:k=read(P/'choice.json')['run']
    tag=lock(folder,js,k,gs,[]if folder.startswith(('parity','mini'))else ['choice.json','capacity_choice.py'])
    args=[(j,folder,tag,k,gs)for j in js]
    if n==1:
        for a in args:one(a)
    else:v.pool(one,args,n)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
