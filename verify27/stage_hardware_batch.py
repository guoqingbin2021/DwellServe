import sys, json, gzip
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_run, rounds
from resident import Farm, Q

if __name__ == '__main__':
    out = Q / 'stage_hardware'
    out.mkdir(exist_ok=True)
    farm = Farm(Q / 'reference')
    try:
        farm.boot()
        for i in range(12, 24):
            p = out / f'{i:02d}.json'
            if p.exists():
                continue
            farm.boot()
            z = stage_run.run_one(rounds.schedule()[i], farm)
            p.write_text(json.dumps(z, separators=(',', ':')), encoding='utf8')
            timely = sum(1 for x in z['loss'].values() if x.get('pause') is not None and x['pause'] <= 1)
            print(i, z['job']['arm'], 'loss', len(z['loss']), 'timely', timely,
                  'pause', [None if x.get('pause') is None else round(x['pause'], 4) for x in z['loss'].values()], flush=True)
    finally:
        farm.close()
