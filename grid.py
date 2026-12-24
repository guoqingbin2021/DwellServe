"""Run live replays with bounded parallelism, matching every arm to the included logs."""
import argparse,json,subprocess,sys,concurrent.futures
from pathlib import Path
R=Path(__file__).resolve().parent
def run(x):
    task,k,arms=x
    return subprocess.run([sys.executable,'-B',str(R/'replay.py'),'--seed',str(task['seed']),'--load',str(k),'--arms',*arms],
                          check=True,stdout=subprocess.PIPE,text=True).stdout
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--seed',type=int)
    p.add_argument('--load',type=int,choices=[4,8])
    args=p.parse_args()
    assert args.workers>0 and __debug__
    cfg=json.loads((R/'evidence/panel/lock.json').read_bytes())
    jobs=[(j,k,cfg['arms']) for j,k in cfg['tasks'] if args.seed in (None,j['seed']) and args.load in (None,k)]
    if not jobs:raise ValueError('No matching site-day')
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)as e:
        for i,x in enumerate(e.map(run,jobs),1):print(x,i,'of',len(jobs),flush=True)
