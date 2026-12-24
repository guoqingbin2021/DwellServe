from lab import *
def model(phase,j,arm):
    if arm=='spread':return create(base(j,phase,'spread'),'zero')
    if arm=='keep':
        p=base(j,phase,'spread')('keep')
        return flow(wrap(build(p,False,False),'keep'))
    raise ValueError(arm)
def match(c):run_arms(c,model)
if __name__=='__main__':
    tasks=commit_plan('all',['spread','keep'],['lab.py','matched_pressure.py'],'Full load unchanged. Match the existing load-first placement exactly, with or without active retirement. No slot hold, no additional dispatch at a queue. Reproduce the archived load baseline for every metric, charge, and loss. Primary per-exit timely share, fault-related and all-cause misses, waiting and price. Confirm donor and recipient attribution when active. Compare also to duration Retire and prior Reuse. Exploratory only.','matched')
    pool(match,tasks,23)

