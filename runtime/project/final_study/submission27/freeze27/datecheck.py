from pathlib import Path
import csv,json,collections,datetime,os,re,hashlib
Q=Path(__file__).resolve().parent;H=Q.parent;U=H.parents[2]
def paths():
    paths=[U/f for f in json.loads((H/'calendar-audit.json').read_bytes())['sources']]
    for p in [*H.glob('*/**/lock.json'),*H.glob('**/*holdout.json'),*H.glob('**/*plan.json'),*H.glob('**/*lock.json')]:
        if Q not in p.parents and 'tmp' not in p.parts and p.stat().st_size<12000000:paths.append(p)
    return sorted(set(paths))
def explore():
    used=set();sources={};days=set()
    def parse(v):
        if isinstance(v,dict):
            if v.get('site') in ('jpl','caltech','palo') and 'day' in v:used.add((v['site'],v['day']))
            for x in v.values():parse(x)
        if isinstance(v,list):
            if len(v)>1 and v[0] in ('jpl','caltech','palo') and isinstance(v[1],str):used.add((v[0],v[1]))
            for x in v:parse(x)
    for f in paths():
        if not f.is_file():continue
        b=f.read_bytes();d=re.findall(rb'"(20[12][0-9]-\d\d-\d\d)"',b)
        if not d:continue
        days.update(v.decode()for v in d)
        parse(json.loads(b));sources[str(f.relative_to(U))]=hashlib.sha256(b).hexdigest()
    out=[]
    for site in ['caltech','jpl','palo']:
        with (U/'v5/datasets'/(site+'.csv')).open()as f:rows=list(csv.DictReader(f))
        present={r['day']for r in rows};start=collections.Counter(q['day']for q in rows if int(q['start'])<=960<int(q['end']))
        for d in sorted(present):
            if d<'2019-07-01' or str(datetime.date.fromisoformat(d)+datetime.timedelta(days=1))not in present or (site,d)in used:continue
            if start[d]>=8:out.append([site,d,start[d],d in days])
    print(len(used),len(days),len(sources),collections.Counter((s,t)for s,d,m,t in out))
    (Q/'inventory.json').write_text(json.dumps(dict(pool=out,seen=sorted(used),sources=sources),sort_keys=True))
if __name__=='__main__':explore()
