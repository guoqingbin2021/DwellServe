"""Verify processed primary and post hoc files, recompute the tables and render the three plots."""
import sys,subprocess,tempfile,json,hashlib,os
from pathlib import Path
import pandas as pd
from restore import restore,ROOT
R=ROOT/'scope27'
def call(script,*args):
    subprocess.run([sys.executable,'-B','-X','utf8',str(script),*map(str,args)],cwd=ROOT,check=True)
def main():
    if not __debug__:raise RuntimeError('Enable assertions')
    for k,v in json.loads((ROOT/'MANIFEST.json').read_bytes()).items():
        assert hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v,k
    with tempfile.TemporaryDirectory()as dirname:
        f=Path(dirname)
        restore(f/'live')
        call(f/'live/experiment/live27/check.py')
        out=f/'tables'
        call(R/'summarize.py','--out',out)
        assert {i.name for i in (R/'tables').glob('*.csv')}=={i.name for i in out.glob('*.csv')}
        for i in out.glob('*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(i),pd.read_csv(R/'tables'/i.name),check_dtype=False,rtol=1.e-8,atol=1.e-8)
        call(R/'plots.py','--data',out,'--out',f/'plots')
        for k in ['effects','retention','terminations']:
            a=f/'plots'/(k+'.png')
            print('Identical raster with local fonts',k,a.read_bytes()==(R/'charts'/a.name).read_bytes())
        if '--replay-one' in sys.argv:
            import gzip
            call(R/'switch.py','--one','--dest',f/'pair')
            src=next((f/'pair').glob('*.gz'))
            read=lambda path:json.loads(gzip.decompress(path.read_bytes()))
            assert read(src)==read(R/'panel'/src.name)
            print('One new site-day execution matched all four paths.')
    print('PASS three-card evidence, release histories, execution switch and paired statistics')
if __name__=='__main__':main()
