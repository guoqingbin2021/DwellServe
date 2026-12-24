from device_plan import P,ROOT,sha,select,json
def gate(c,elapsed,idx,dynamic,cal):
    if idx>0 and not dynamic:return None
    v=select(c['costs'][idx:],c['slack']-elapsed,
        (c['available']-max(c['step'],cal['step']))/cal['inflate'],c['step'],'suffix')
    if not v or (dynamic and v['start']!=0):return None
    return dict(v,start=idx+v['start'],end=idx+v['end'])
def make():
    from opportunity import S
    from profile_cost import solo,records
    rows=[x for card in (0,1)for x in records(card)if x['n']<=1024]
    assert len(rows)==48
    cal=dict(step=max(v['post_alone']for v in rows),inflate=max(v['alone']/solo(v['n'],v['p'])for v in rows))
    orig=json.loads((P/'device.json').read_bytes())
    for c in orig['cases']:
        c['order']=[dict(min='safe',whole='online').get(k,k)for k in c['order']]
        c['plans']['safe']=gate(c,0.,0,False,cal)
        c['plans']['online']=None
    orig['cal']=cal
    orig['inputs']={name:sha(P/name) for name in ['safe.md','safe_plan.py','safe_probe.py','windows_policy.py','device.json','device_plan.py']}
    with (P/'guard.json').open('x')as f:json.dump(orig,f,sort_keys=True)
    print(sha(P/'guard.json'),cal)
def spec():
    v=json.loads((P/'guard.json').read_bytes())
    assert all(sha(P/name)==sig for name,sig in v['inputs'].items())
    return v
if __name__=='__main__':make()
