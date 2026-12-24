"""Read the registered weekend and following drain day. Retain all old weekday-only
training rows. Invoked only for the blocked Sat/Sun jobs. Scores and policy unchanged."""
from validation import *
import csv
import validation as locked_module
from functools import lru_cache
@lru_cache(None)
def raw(site):
    with (t.wl.d.DATA/(site+'.csv')).open(encoding='utf8')as f:
        return [(r['day'],int(r['start']),int(r['end']),r['group']) for r in csv.DictReader(f)]
def patched(j):
    d=dt.date.fromisoformat(j['day']);assert d.weekday()>=5
    forward={str(d),str(d+dt.timedelta(days=1))}
    def read(site):
        return [v for v in raw(site)if v[0]in forward or dt.date.fromisoformat(v[0]).weekday()<5]
    with t.patch.object(t.wl.d,'records',read):return getwork(j)
def one(cell):
    with t.patch.object(locked_module,'getwork',patched):
        job(cell)
if __name__=='__main__':
    tasks=[(ph,j)for ph,j in readplan()if dt.date.fromisoformat(j['day']).weekday()>=5]
    assert len(tasks)==87
    stable(H/'weekend-lock.json',dict(parent=digest(H/'freeze.json'),seeds=[q['seed']for p,q in tasks],code=digest(H/'weekend.py'),correction='Original records() silently excludes Saturday and Sunday before workload construction. For these empty jobs restore the two registered dates from raw CSV, keeping prior history weekday-only. No changes to strategy or seeds. Report separately.'))
    if sys.argv[1]=='run':pool(one,tasks,7)
    else:print('preflight',len(tasks),len(patched(tasks[0][1])[0][7]))

