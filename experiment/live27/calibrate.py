"""Persist the component corrections using only the calibration matrix."""
from plan import R,sha,save
import time,json
from a40_audit import plan,table,fit,pd
rows=[];original={}
for j in plan['jobs']:
    if j['phase']!='cal':continue
    f=R/f"measured/{j['id']:03d}.json"
    while not f.exists():time.sleep(2)
    time.sleep(.05)
    z=json.loads(f.read_bytes())
    assert j==z['job']
    original[f.name]=sha(f);rows.extend(table(z)[0])
assert len(rows)==36
c=fit(pd.DataFrame(rows))
save(R/'calibration-lock.json',dict(inputs=original,coefficients=c,code={f:sha(R/f)for f in ['a40_audit.py','counterclock.py','calibrate.py']}))
print('Component factors and hashes saved',c)
