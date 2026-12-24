"""Verify post-freeze controls with NumPy and pandas. Never load weights, launch workers or write evidence."""
import tempfile,os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
from post import *
from timing import steady,live,sha,load
from outcomes import analyse
from pilot import summary
def main(out):
    if not __debug__:raise RuntimeError('Use Python without -O')
    for key,val in {'protocol.json':'36d22c7fdd552585488b846cbc87a6166dd9ee2f1fa696cfb4287b7e11cea670',
                    'controller_plan.json':'abe89b15cbf03ff29e78101e35646dc69b76cf0c81d4060d55660d7b75241a3e',
                    'load_lock.json':'06bf002550666dbc3f5140b7d0838ecaf161938b6a73bdc01131ffdc3d313292'}.items():
        assert sha(Q/key)==val,key
    if (H/'runtime').is_dir():
        files=load(H/'MANIFEST.json')
        for f,d in files.items():assert sha(H/f)==d,f
    for folder,pat,count in [('capacity','*.gz',648),('paired','*.gz',486),('dry01','*.gz',24),('hardware','*.gz',24),('reference','*.json',5),('steady','*-*-*.json',72),('live','*-*.json',90)]:
        assert len(list((Q/folder).glob(pat)))==count,folder
    out.mkdir(exist_ok=True)
    post(out);analyse(out)
    csv(pd.DataFrame(steady(out)+live(out)),out/'timing.csv');summary(out)
    # Two independent parsers of the unchanged full-stream Joint pair.
    s=pd.read_csv(out/'sessions.csv')
    b=s.query("k==8 and before=='Joint-off' and after=='Joint'").groupby(['B0','B1','A0','A1'])['count'].sum()
    c=pd.read_csv(out/'turnover.csv')
    assert (b.reset_index().to_numpy()==c.to_numpy()).all()
    for k,w in [(4,12084),(8,24124)]:
        r=pd.read_csv(out/'totals.csv').query('k==@k')
        assert len(r)==10 and r.N.eq(w).all()
    if out.resolve()!=(Q/'tables').resolve():
        paths=sorted(p.name for p in (Q/'tables').glob('*.csv'))
        assert paths==sorted(p.name for p in out.glob('*.csv'))
        for name in paths:
            pd.testing.assert_frame_equal(pd.read_csv(Q/'tables'/name),pd.read_csv(out/name),check_exact=False,rtol=1e-8,atol=1e-9)
        print('All',len(paths),'follow-up tables matched. Both frozen controllers retained.')
if __name__=='__main__':
    if sys.argv[1:]==['--write']:main(Q/'tables')
    else:
        assert len(sys.argv)==1
        with tempfile.TemporaryDirectory()as t:main(Path(t))
