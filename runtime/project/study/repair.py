"""One second-stage temporal check. All eligible shared dates, no selection by results."""
from workload import schedules,d,datetime,collections
from diagnose import run,FILES
def schedule():
    used={j["day"] for tag in ("train","validation") for j in schedules(tag)}
    sites=("jpl","caltech","palo")
    days=[]
    for site in sites:
        rows=d.records(site)
        present=collections.Counter(t for t,a,b,u in rows if a<=960<b)
        anydays={t for t,a,b,u in rows}
        days.append({t for t in present if '2019-11-01'<=t<'2020-03-01' and t not in used and
            present[t]>=8 and datetime.date.fromisoformat(t).weekday()<4 and
            str(datetime.date.fromisoformat(t)+datetime.timedelta(days=1)) in anydays})
    chosen=sorted(set.intersection(*days))
    assert len(chosen)==35
    a=['bound','balance','bound_greedy','joint','risk','load','timer','frugal','risk_full','load_full','risk_need','load_need','future']
    tasks=[]
    for i,day in enumerate(chosen):
        for k,site in enumerate(sites):
            tasks.append((dict(phase_id='repair',phase='validation',day=day,site=site,profile='8B',seed=2300000+100*k+i,
                domain='trace',work_frac=.12),a))
    for j in schedules('validation'):
        if j['domain']!='trace':
            seed=j["seed"]+100000
            tasks.append((dict(j,phase_id="repair",seed=seed,day=str(seed)),a))
    return tasks
if __name__=='__main__':
    run("repair",schedule(),FILES+["repair.py"],"""Secondary local replay; no cloud. Frozen occupancy restriction applied to guard+price for initial admission only. 20% memory 12% work. Reuses validation task families, other historical project overlap possible. All 35 new common dates, three sites per calendar cluster. Primary comparisons bound vs joint (repair effect), balance (opportunity price), bound_greedy (solver), timer and frugal. Show all including safer static baselines. Primary D10 paired within date-site, A10 protection, H, G secondary. 30000 calendar bootstrap samples. Report joint bands for these 5 x 2 primary effects. Require improvement in both D and A against strong controls before cloud. Synthetic 12+12 schedules secondary, resample within group size. No refitting to this set.""")

