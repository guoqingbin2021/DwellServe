"""One transparent control for the timing certificate. Same candidates and timing,
release on any missing historical generated position, regardless of time."""
from matched_pressure import *
def comparable(phase,j,arm):
    assert arm=='lag'
    parent=model(phase,j,'spread')
    class Lag(parent):
        def decide(self,inputs,y):
            assert inputs[0]==0 and inputs[1]>0
            if not y:self.rv['recoverable_released']+=1
            return super().decide(inputs,1)
    return Lag
def check(c):run_arms(c,comparable)
if __name__=='__main__':
    tasks=commit_plan('all',['lag'],['lab.py','matched_pressure.py','simple_retire.py'],'One fixed, aggressive stale rule. All candidates, original scans and the identical load-first primary chooser. Does it matter to avoid discarding potentially catchable replicas? Compare to spread with the serial-time certificate. Report even if indistinguishable. No threshold sweep.','lag')
    pool(check,tasks,14)
