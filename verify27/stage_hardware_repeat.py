import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_run, rounds
from resident import Farm, Q

if __name__ == '__main__':
    out = Q / 'stage_hardware_repeat'
    out.mkdir(exist_ok=True)
    farm = Farm(Q / 'reference')
    try:
        farm.boot()
        for i in range(16, 20):
            farm.boot()
            z = stage_run.run_one(rounds.schedule()[i], farm)
            (out / f'{i:02d}.json').write_text(json.dumps(z, separators=(',', ':')), encoding='utf8')
            print(i, z['job']['arm'],
                  sum(1 for x in z['loss'].values() if x.get('pause') is not None and x['pause'] <= 1),
                  [None if x.get('pause') is None else round(x['pause'], 4) for x in z['loss'].values()],
                  flush=True)
    finally:
        farm.close()
