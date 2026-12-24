from opportunity import S,sys
sys.path.insert(0,str(S/'placement_balance'))
from constrained_placement import Router
def spread(sim,s,need,exclude):
    h=Router('spread',0.,True).pick(sim,s,need,exclude)
    if h is not None and sim.scoring():sim.c['cohost']+=int(bool(h.prim))
    return h
