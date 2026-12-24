"""CPU verification from an unpacked live validation archive."""
import sys,os,hashlib,tempfile,json,subprocess,shutil
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def call(*args):
    subprocess.run([sys.executable,'-B','-X','utf8',*map(str,args)],cwd=R,check=True)
def compare(p,q):
    if sha(p)==sha(q):return
    if p.suffix=='.csv':
        pd.testing.assert_frame_equal(pd.read_csv(p),pd.read_csv(q),check_dtype=False,rtol=2e-8,atol=2e-8)
    elif p.suffix=='.json':
        a=json.loads(p.read_bytes());b=json.loads(q.read_bytes())
        assert set(a)==set(b)
        for k in a:assert abs(a[k]-b[k])<1.e-7
    else:raise AssertionError(q)
def main():
    if not __debug__:raise RuntimeError('Checks require assertions')
    archive=R.parent.parent
    if (archive/'MANIFEST.json').exists():
        m=json.loads((archive/'MANIFEST.json').read_bytes())
        for name,val in m.items():assert sha(archive/name)==val,name
        print(len(m),'files match manifest')
    frozen=json.loads((R/'calibration-lock.json').read_bytes())
    for name,h in frozen['code'].items():assert sha(R/name)==h
    for name,h in frozen['inputs'].items():assert sha(R/'measured'/name)==h
    assert len(frozen['inputs'])==18
    assert frozen['coefficients']==json.loads((R/'results/coefs.json').read_bytes())
    with tempfile.TemporaryDirectory()as folder:
        wd=Path(folder)
        for code,args in [('a40_audit.py',[wd]),('analysis.py',[wd]),('retention.py',[wd]),('bounds.py',[wd]),('slack.py',[wd]),('charts.py',[wd])]:call(R/code,*args)
        for path in sorted((R/'results').iterdir()):
            if path.suffix in ('.csv','.json'):compare(path,wd/path.name)
        for s in ('live-pairs','timing','survival'):
            print(s,'rendering identical:',sha(wd/(s+'.png'))==sha(R/'results'/(s+'.png')))
        sys.path.insert(0,str(R))
        import frozen_audit
        frozen_audit.collect().to_csv(wd/'witnesses.csv',index=False,lineterminator='\n')
        compare(R/'witnesses.csv',wd/'witnesses.csv')
    print('PASS paired raw data, timing, observed exits and archived exposure analysis')
if __name__=='__main__':main()
