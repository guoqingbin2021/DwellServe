"""Update only the same historical features. No current end times or identities emitted."""
from functools import lru_cache
from collections import defaultdict
from datetime import date,timedelta
from strict2 import v
@lru_cache(3)
def days(site):
    return sorted(v.t.ft.d.records(site))
def refresh(j,hosts):
    ft=v.t.ft
    before=str(date.fromisoformat(j['day'])-timedelta(days=1))
    hist=defaultdict(list)
    for dt,a,b,key in days(j['site']):
        if dt>=before:break
        if key and b<=1440:hist[key].append((a,b))
    with v.t.patch.object(ft,'frozen',lambda site:hist):
        u,p=ft.rows(j,hosts)
        assert u==60
    return p
