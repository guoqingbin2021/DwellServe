"""Run an optional fresh hardware matrix or matched CPU replay in an isolated copy."""
import os,sys,json,tempfile,subprocess,shutil,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['one','ledger','smoke','matrix'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if not (HERE.parent.parent/'MANIFEST.json').is_file():raise RuntimeError('Use the unpacked validation archive')
    if a.out.exists():raise FileExistsError(a.out)
    if a.mode in ['smoke','matrix']:
        if not a.weights or len(list(a.weights.glob('model-*.safetensors')))!=5:raise ValueError('A local five-shard Qwen3-8B BF16 model is needed')
    # A copy prevents any replacement of the original observations.
    with tempfile.TemporaryDirectory() as tmp:
        wd=Path(tmp)/'run'/'study'/'project'
        shutil.copytree(HERE.parent,wd,ignore=shutil.ignore_patterns('__pycache__'))
        q=wd/'live27'
        def call(script,*args):subprocess.run([sys.executable,'-B','-X','utf8',str(q/script),*map(str,args)],cwd=wd,check=True)
        if a.mode in ['one','ledger']:
            (q/'ledger').rename(q/'saved-ledger')
            call('ledger.py','trial' if a.mode=='one' else str(a.workers))
            import gzip
            for f in (q/'ledger').glob('*.gz'):
                observed=json.loads(gzip.decompress(f.read_bytes()))
                original=json.loads(gzip.decompress((q/'saved-ledger'/f.name).read_bytes()))
                assert observed==original
            shutil.copytree(q/'ledger',a.out)
        else:
            # No model copy. Set paths in the isolated temporary GPU adapter, preserving the probe code.
            name='smoke-repeat'if a.mode=='smoke'else 'new-matrix'
            adapter=q/'launch_local.py'
            adapter.write_text('''from pathlib import Path
import os,sys
import run
sys.path.insert(0,str(run.H/'restart27'))
import fast
fast.W=run.W=Path(os.environ['DS_WEIGHTS'])
if __name__=='__main__':run.run(run.R/sys.argv[1],sys.argv[1].startswith('smoke'))
''',encoding='utf8')
            os.environ['DS_WEIGHTS']=str(a.weights.resolve())
            call(adapter.name,name)
            shutil.copytree(q/name,a.out)
            if a.mode=='matrix':
                (q/'measured').rename(q/'saved-matrix')
                (q/name).rename(q/'measured')
                for script in ['a40_audit.py','analysis.py','charts.py']:call(script,'recomputed')
                shutil.copytree(q/'recomputed',a.out/'recomputed')
if __name__=='__main__':main()
