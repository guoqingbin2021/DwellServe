from matched_pressure import *
from withhold import isolate
def maker(phase,j,arm):return isolate(model(phase,j,'spread'))
def run(c):run_arms(c,maker)
if __name__=='__main__':
    tasks=commit_plan('all',['embargo'],['lab.py','matched_pressure.py','embargo.py','../withhold.py'],'Controlled diagnostic. Same Load Retire, ordinary admission and recovery. Quarantine unused retired capacity only from new standby commitments. Other endpoints, ordinary evictions and all budgets available.','area')
    pool(run,tasks,15)
