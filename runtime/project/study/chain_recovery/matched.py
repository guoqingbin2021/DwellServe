from maintain import *
BASE=['base_bound','base_load','base_risk','rank','spread','flat','duration']
UPGRADE={'room_rank':'rank','room_spread':'spread','room_flat':'flat','room_bound':'base_bound'}
ADDED=['clear','growth','keep']+list(UPGRADE)
def placement(j,a):
    if a.startswith('base_'):return make_controller(a[5:],'safe')
    return controller(j,a) if a in ('rank','spread')else strategy(j,a)
def upgraded(j,m):
    if m in FIRST:return rule(j,m)
    assert m in ADDED
    return maintained(placement(j,UPGRADE.get(m,'duration')),m not in ('clear','growth'),m!='keep',m!='clear')
def worker(x):execute(*x,upgraded)
def lock():
    freeze('matched',['matched.py','comparison.md','maintain.py','maintain.json','common.py','origin.py','origin_duration.csv'],ADDED,
        'Room compared against all first arms and matched alternatives without changing simulation or resource budgets. See comparison.md.')
if __name__=='__main__':
    lock()
    if 'report'not in sys.argv:launch(worker,[(j,m)for j in alljobs()for m in ADDED],25)
    overview(BASE+FIRST+ADDED)
