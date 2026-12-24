import sys
sys.path.insert(0, str(__file__).rsplit('\\', 2)[0])
import stage_run, rounds
from resident import Farm, Q

if __name__ == '__main__':
    farm = Farm(Q / 'reference')
    try:
        farm.boot()
        z = stage_run.run_one(rounds.schedule()[19], farm)
        print('job', z['job'])
        print('timely', sum(1 for x in z['loss'].values() if x.get('pause') is not None and x['pause'] <= 1))
        print('loss', z['loss'])
        print('stage_log', z.get('stage_log'))
    finally:
        farm.close()
