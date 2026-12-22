"""Regression on the exact historical failure panel. Do not replace the frozen evaluation.
Original legacy stream pacing, prediction features, deadlines and all 216 schedules.
"""
from ds_probe36 import *
from lease import wrap
from on_demand import on_demand
import locked as frozen
ARMS=('retire','keep','load','fixed','fixed_keep','demand_retire','demand_keep')
BASELINE={'retire':'duration.release','keep':'duration.keep','load':'spread.release'}
def make(j,method,g):
    arm=method.removeprefix('recheck_')
    parent=frozen.model(j,BASELINE.get(arm,'duration.keep'if arm.endswith('keep')else'duration.release'),g)
    if arm.startswith('demand_'):return on_demand(parent)
    return wrap(parent,'fixed'if arm.startswith('fixed')else arm)
def run(j):
    path=BASE/'original'/f"{j['seed']}.json"
    if path.exists():return
    b,p,_=frozen.pack(json.dumps(j,sort_keys=True))
    first=None;results={}
    for method in ARMS:
        x,z=execute(j,100,'m20','recheck_'+method,b,p,make,first)
        if first is None:first=z
        assert x['policy']['all_A']==z['A_all_turns']
        x['row'].update(method=method,panel='original_recheck')
        if method.endswith('keep'):assert x['row']['released']==0
        if method in BASELINE:
            ref=frozen.read(frozen.CONF/f"{j['seed']}-{BASELINE[method]}.json.gz")
            assert ref['lock']==t.sha(frozen.ROOT/'confirmation-lock.json')
            for f in ('N','digest','timing_digest','exits','D','A','within','loss','charged_network_gb','total_work_h','R','ttft_p99','peak','mean_mem','A_all_turns'):
                assert ref[f]==z[f],(j['seed'],method,f)
            assert x['events']==[[len(e['loss']),sum(int(r['within'])for r in e['loss'])]for e in ref['exits_detail']]
            x['archived_metrics_match']=True
        results[method]=x
    write(path,results)
if __name__=='__main__':
    spec=frozen.ROOT/'confirmation-lock.json'
    jobs=json.loads(spec.read_bytes())['jobs']
    assert len(jobs)==216
    (BASE/'original').mkdir(exist_ok=True)
    write(BASE/'original-plan.json',dict(jobs=jobs,arms=ARMS,legacy_manifest=t.sha(spec),parent=t.sha(BASE/'demand-plan.json'),code={n:t.sha(BASE/n)for n in ['lease.py','takeover.py','on_demand.py','original_check.py','takeover_window.py','ds_cover_controller.py','ds_probe36.py']},
      scope='Regression only. The original 41021 sessions that showed a near-null Retire vs Keep contrast. Preserve all dates, workload and legacy pacing; reproduce original Retire, Keep and Load. Apply the identical continuous and demand checks without changing any parameters. Paired 30000 date and 7-day repetitions. One family: three Retire-minus-Keep comparisons, fixed and demand vs original Retire and vs Load, four metrics each. Report costs and unsuccessful outcomes. Do not call this an independent result.'))
    pool(run,jobs,int(sys.argv[1]))
