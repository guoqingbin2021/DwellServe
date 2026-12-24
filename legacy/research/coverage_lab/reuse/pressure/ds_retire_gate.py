"""Portable controller. Inputs are current observations; no future loss, workload or evaluation boundary."""
SLOT=12512
SCALE=1000000
UNIT=SLOT*SCALE
def protect(balance,period,slots,overdue,active,urgent):
    assert balance>=0 and period==1 and slots>=0
    return int(bool(overdue and active and not urgent and slots==1 and balance>=period*UNIT))
def retire(n,step,limit,eligible,busy):
    return int(bool(eligible and not busy and n*step>limit))
def consume(free,tagged,demand):
    assert free>=tagged>=0 and 0<=demand<=free
    return max(0,tagged+demand-free)

