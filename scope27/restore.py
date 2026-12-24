"""Materialize the standalone live validation tree from shared files, without rerunning trials."""
from pathlib import Path
import hashlib,shutil,json,argparse
ROOT=Path(__file__).resolve().parent.parent
def restore(dst):
    dst=Path(dst).resolve()
    dst.mkdir(parents=True,exist_ok=False)
    old=ROOT/'scope27/live_index'
    m=json.loads((old/'MANIFEST.json').read_bytes())
    for k,v in m.items():
        if k.startswith('experiment/freeze27/github/'):
            p=ROOT/k[len('experiment/freeze27/github/'):]
        elif k.startswith('experiment/'):
            p=ROOT/k
        else:p=old/k
        assert hashlib.sha256(p.read_bytes()).hexdigest()==v,k
        f=dst/k
        assert dst in f.resolve().parents
        f.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(p,f)
    shutil.copyfile(old/'MANIFEST.json',dst/'MANIFEST.json')
    print('Verified and restored',len(m),'three-GPU study files')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('directory')
    restore(ap.parse_args().directory)
