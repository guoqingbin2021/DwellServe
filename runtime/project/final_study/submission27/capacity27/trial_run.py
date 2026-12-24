from churn import P,O,plan,mod,base,v,thin,prep,simulate,small,read,sys,math,traceback,Counter
from causal import admission
from policy import controller
from offline import oracle
from exclusive import controller as exclusive
def create(j,mode,g,count):
    if mode=='one':return exclusive(j,mode,count)
    rule='filter' if mode=='place'else 'keep'
    cls=controller(lambda z:base.prototype(j,'prior',z),'recent_fit_chain_roll_burst_'+rule)
    caps=[x*y for x,y in zip(base.CAP,plan['grid'][g][3:])]
    return admission(oracle(cls,'online'),mode,caps,count)
def one(args):
    j,q,tag,k,arms,gs,fresh=args
    f=q/(str(j['seed'])+'.gz')
    if f.exists():assert v.getfile(f)['tag']==tag;return
    if fresh:
        from fresh_bank import fresh as datasets
        orig,_=datasets(j)
        b,idx=thin(j,orig,k)
        h=mod.refresh(j,[(g,t,None,m,u) for g,t,end,m,u in b[3]])
    else:b,h=prep(j,k)
    rows={};ref=None
    for grid in gs:
        rows[grid]={}
        for mode in arms:
            count=Counter()
            try:
                maker=None if mode in ('online','off')else lambda:create(j,mode,grid,count)
                x,z=simulate(j,b,h,grid,mode,ref,maker)
                if ref is None:ref=z
                x['counters']=dict(count)
                rows[grid][mode]=x
            except Exception:
                print("FAIL",j,mode,traceback.format_exc(),flush=True);raise
    v.emit(f,dict(tag=tag,rows=rows))
def run(folder,n):
    q=P/folder;q.mkdir(exist_ok=True);lock=q/'lock.json'
    k=read(P/'choice.json')['run'];fresh=folder.startswith('fresh')
    arms=['online','quota','priority','account','place','coupled'];gs=['base','both4','high']
    sources=['trial_run.py','causal.py','protocol.json','steady.py','choice.json','exclusive.py','churn.py']
    if fresh:
        from fresh_bank import heldout
        cfg=read(P/'future.json');arms=cfg['arms'];gs=cfg['grid']
        sources+=['fresh_bank.py','split_new.py','issues.json','tasks.json','future.json','dev/lock.json']
        jobs=[j for ph,j in heldout()]
    else:
        jobs=small(base.tasks('panel'))
        if folder.startswith('check'):jobs=jobs[::12];gs=['base']
    v.stable(lock,dict(k=k,arms=arms,jobs=jobs,grid=gs,sources={x:v.digest(P/x)for x in sources},prior=v.digest(P/'restricted/lock.json'),
                       aim='development selection by highest T at base given D,A,wait in aggregate no higher than online, else take highest T among new policies with D,A no higher for diagnosis. Report every cell. No repeated selection on fresh.'))
    counts={j['day']+j['site']:j['seed']for ph,j in base.tasks('panel')}
    jobs.sort(key=lambda j:-len(read(P/'steady'/(str(counts[j['day']+j['site']])+'.gz'))['rows'][-1]['idx']))
    args=[(j,q,v.digest(lock),k,arms,gs,fresh)for j in jobs]
    if n==1:
        for a in args:one(a)
    else:v.pool(one,args,n)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
