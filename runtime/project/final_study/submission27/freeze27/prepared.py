"""Export only initialized workload shapes and predictor outputs. Remove stable visitor IDs."""
from testpanel import *
from concurrent.futures import ProcessPoolExecutor
def prep(j):
    swap_table()
    b,h,pred=supply(j,8)
    E,R,g,raw,dw,dur,w,tasks,old=b
    def compact(profile):
        from collections import Counter
        return sorted(Counter(profile).items())
    profiles=[];hours={};hosts=[]
    for i,(group,ts,te,m,u)in enumerate(raw):
        a,c=dw.profile(m,u)
        hour=int(m//60)%24
        if hour not in hours:hours[hour]=compact(c)
        profiles.append(None if a is c or a==c else compact(a))
        hosts.append((group,ts,te,m,i+1))
    row=dict(visits=hosts,hours=hours,profiles=profiles,dur=dur['agent'].tolist(),w=w,requests=tasks,
             baseline=[[i,t,r]for (i,t),r in sorted(h.items())],forecast=[[i,t,r]for (i,t),r in sorted(pred.items())])
    path=Q/'inputs'/f"{j['seed']}.gz"
    if not path.exists():v.emit(path,row)
    assert d.read(path)['requests']==json.loads(json.dumps(tasks))
    return [j,len(tasks),len(hosts),len(h),sha(path)]
if __name__=='__main__':
    (Q/'inputs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(5)as pool:
        results=[]
        for i,x in enumerate(pool.map(prep,[j for _,j in C['tasks']])):
            results.append(x);print(i,x[1:4],flush=True)
    seal(Q/'inputs/index.json',results)
