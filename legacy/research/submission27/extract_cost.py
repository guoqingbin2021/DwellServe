from pathlib import Path
import json,sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H/'analysis'))
import budget
pc=json.loads((H/'fair-lock.json').read_bytes())
v=[r for ph,k in pc['jobs'] for r in json.loads((H/'cost'/(str(k)+'.json')).read_bytes())]
budget.write('cost_jobs',v)
budget.run()
for k in ('cost_measured','cost_mix'):
    import csv
    for a in csv.DictReader(open(H/'analysis'/(k+'.csv'))):
        print(a['phase'],a.get('arm',a.get('cap')),*(round(float(a[q]),3)for q in (('percent','T','gpu','network','D','A') if 'percent'in a else ('eligibility','T','delta_T','delta_D','delta_A'))))

