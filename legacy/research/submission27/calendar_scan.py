from pathlib import Path
from collections import Counter
import datetime as dt,json,os,csv,re,hashlib
H=Path(__file__).resolve().parent;U=H.parents[2]
def audit():
    history=set();names={}
    for p,dirs,files in os.walk(U):
        r=Path(p)
        dirs[:]=[d for d in dirs if d not in ['.git','__pycache__','vendor','weights','datasets','trace','node_modules','.venv','submission27','cache','confirmation','confirm','__MACOSX','raw','figues','tools']]
        for f in files:
            if not re.search('(jobs|lock|plan|cohort|split|dates|calendar|roster|manifest|partition|experiment|scenarios|training).*json$',f.lower()):continue
            x=r/f
            if x.stat().st_size>12000000:continue
            keys=set(a.decode() for a in re.findall(rb'"\s*(20(?:19|20|21|22)-\d\d-\d\d)\s*"',x.read_bytes()))
            if keys:
                names[str(x.relative_to(U))]=sorted(keys)
                history|=keys
    remain=[]
    for site in ['jpl','caltech','palo']:
        with (U/'v5/datasets'/(site+'.csv')).open()as f:rows=list(csv.DictReader(f))
        present={q['day']for q in rows};start=Counter(q['day']for q in rows if int(q['start'])<=960<int(q['end']))
        by=[k for k in sorted(present)if k>='2019-07-01'and str(dt.date.fromisoformat(k)+dt.timedelta(days=1)) in present and start[k]>=8]
        print(site,len(by),'new',Counter(dt.date.fromisoformat(k).weekday()for k in by if k not in history))
        remain.extend((site,k,start[k])for k in by if k not in history)
    print(len(names),len(history),len(remain));print(Counter(k[:4]for _,k,n in remain))
    (H/'calendar-audit.json').write_text(json.dumps(dict(available=remain,sources=names),sort_keys=True),encoding='utf8')
if __name__=='__main__':audit()
