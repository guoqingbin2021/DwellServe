"""Replay one group or all groups into an empty temporary tree, preserving stored results."""
from fresh import *
import late
def verify(out,ref):
    for f in out.glob('*.gz'):
        x=read(f);y=read(ref/f.name)
        if 'rows'in x:
            assert set(x['rows'])==set(y['rows'])
            for a,r in x['rows'].items():
                s=y['rows'][a]
                for field in ['mask','detail','why','counts']:assert r[field]==s[field],(f,a,field)
                for field in ['N','gen','gen_ok','timing','gpu_us','A','D','A_drain','wait99']:assert r['row'][field]==s['row'][field]
                for field in ['actual_extra','ids_all','front_pause']:assert r['seal'].get(field)==s['seal'].get(field)
        else:assert x==y
        print('Verified',f.name,flush=True)
def main(all_groups):
    base=BASE
    with tempfile.TemporaryDirectory()as tmp:
        dest=Path(tmp)/'test27';dest.mkdir()
        import shutil,fresh
        sc=dest.parent/'scope27'
        (sc/'panel').mkdir(parents=True)
        shutil.copyfile(base.parent/'scope27/switch.py',sc/'switch.py')
        for f in ['dispatch.py','fresh.py']:shutil.copyfile(base/f,dest/f)
        for name in ['cost','issues','late','inputs']:(dest/name).mkdir()
        tasks=json.loads((C/'lock.json').read_bytes())['tasks']
        idx=json.loads((base/'inputs/index.json').read_bytes())
        for j,k in tasks if all_groups else [next((j,k)for j,k in tasks if k==4)]:
            name=f"{j['seed']}-{k}-20.gz"
            shutil.copyfile(base.parent/'scope27/panel'/name,sc/'panel'/name)
            with patch.object(late,'BASE',dest):late.replay((j,k))
            for cap in [1.2,2.] if all_groups else [2.]:job((j,k,cap,dest/'cost'))
        for j,*_,tag in idx if all_groups else idx[:1]:
            shutil.copyfile(base/'inputs'/f"{j['seed']}.gz",dest/'inputs'/f"{j['seed']}.gz")
            with patch.object(fresh,'BASE',dest):
                for k in ([4,6,8]if all_groups else[4]):fresh.run((j,k,tag))
        for name in ['cost','issues','late']:verify(dest/name,base/name)
if __name__=='__main__':main('--all'in sys.argv)
