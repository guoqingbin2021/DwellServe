from experiment import *
from ds_release_service import receiver
from ds_cover_controller import build
def tested(policy,name):
    base=policy('retire')
    if name=='fixed':return tracked(wrap(base,name))
    return receiver(tracked(wrap(build(base,False,True),'retire')),name)
def go(cell):
    j,phase,arms=cell
    todo=[a for a in arms if not (HERE/(phase+'_'+a)/(str(j['seed'])+'.gz')).is_file()]
    if not todo:return
    b,p,ref=setup(j,phase)
    for name in todo:
        x,z=simulation(j,b,p,ref,phase,name,lambda policy:tested(policy,name))
        emit(HERE/(phase+'_'+name)/(str(j['seed'])+'.gz'),x)
if __name__=='__main__':
    phase,arms=sys.argv[1],sys.argv[2].split(',')
    js=roster(phase)
    for name in arms:
        (HERE/(phase+'_'+name)).mkdir(exist_ok=True)
        write(HERE/(phase+'_'+name+'.json'),dict(name=name,phase=phase,jobs=[j['seed']for j in js],code={q:t.sha(HERE/q)for q in ('ds_release_service.py','resource_reuse.py','run_layer.py','experiment.py')},scope='Original high load, all 216 schedules. Fixed: trace the old continuous hold. Local: protect the last promotion slot for a verified borrower of local released capacity, or allow the overdue head to yield while the release is valid. Area: one slot-second per 12512 actually observed unused retired position seconds, overdue head only. No rate or resource change. Test T, D, A, realized work, paid traffic, physical lineage. Post hoc.'))
    if sys.argv[3]=='check':go((js[-1],phase,arms))
    else:pool(go,[(j,phase,arms)for j in js],int(sys.argv[3]))
    for a in arms:simple(phase,a)

