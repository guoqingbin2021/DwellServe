"""Paired post hoc execution ablation on the frozen 81 site-days.
An enable flag controls the only change to the controller. Existing arm records
supply the on outcomes. Replay on to add dispatch and acknowledgement counters.
"""
from pathlib import Path
from collections import Counter
import gzip,sys,os,inspect,hashlib,json,time,tempfile,argparse
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
R=Path(__file__).resolve().parent
ARCH=R.parent if (R.parent/'runtime').exists() else R.parent/'freeze27/github'
C=ARCH/'evidence/panel'
sys.path.insert(0,str(ARCH/'runtime/project/final_study/submission27/freeze27'))
import replay_day as rd
import ftrack
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(gzip.decompress(p.read_bytes()))
ARMS=['both_load_marg','keep_joint_marg']
ORIG=rd.build
def single():
    assert sha(Path(ftrack.__file__))=='d64630110a17f78b3f224358a4c5adf1e957c1702aa9c0b4bd4c108f7f60cfba'
    src=inspect.getsource(ftrack.incremental)
    clause='for m in ([124,0] if gen else [0]):'
    assert src.count(clause)==1
    env=dict(vars(ftrack))
    exec(compile(src.replace(clause,'for m in [0]:'),'<disable mixed mode>','exec'),env)
    return env['incremental']
OFF=single()
def observe(cls,counts):
    class Count(cls):
        def push(self,*a,**kw):
            if len(a)>=4 and a[1]=='chunk':
                when,_,hid,(j,n)=a[:4]
                if j.kind=='sb':
                    mixed=j.seq in self.booked
                    counts['mix_started' if mixed else 'serial_started']+=n
                    if not mixed:
                        assert when>=self.now
                        counts['serial_dispatched_s']+=when-self.now
                        counts['serial_until_exit_s']+=max(0.,min(when,self.H[hid].dep)-self.now)
            return super().push(*a,**kw)
        def on_chunk(self,hid,arg):
            j,n=arg
            if j.kind=='sb' and not self.H[hid].gone and self.H[hid].run is j:
                s=self.S[j.sid]
                if s.sb==hid and self.op.get(j.sid) is j:
                    counts['mix_ack' if j.seq in self.booked else 'serial_ack']+=n
            return super().on_chunk(hid,arg)
        def summary(self,*args):
            counts['ordered']=sum(t[1] for t in self.journal)
            counts['chains']=len(self.journal)
            return super().summary(*args)
    return Count
def job(arg):
    j,k,dest=arg
    name=f"{j['seed']}-{k}-20.gz"
    target=dest/name
    digest=sha(Path(__file__))
    if target.is_file():
        rec=read(target)
        assert rec['code']==digest and rec['source']==sha(C/name)
        return
    prev=read(C/name)['rows']
    counts={a:Counter() for a in ARMS}
    counts.update({'off_'+a:Counter() for a in ARMS})
    def build(j,a,pred):
        if a.startswith('off_'):
            with patch.object(ftrack,'incremental',OFF):
                return observe(ORIG(j,a[4:],pred),counts[a])
        return observe(ORIG(j,a,pred),counts[a])
    with patch.object(rd,'build',build),tempfile.TemporaryDirectory() as tmp:
        rd.run((j,k,list(counts),tmp,'switch'))
        out=read(Path(tmp)/name)['rows']
    for a,x in out.items():
        r=x['row'];s=x['seal'];t=counts[a]
        assert t['mix_started']==s.get('served',0)
        assert 0<=t['mix_ack']<=t['mix_started'] and 0<=t['serial_ack']<=t['serial_started']
        assert t['ordered']>=t['mix_started']+t['serial_started']
        assert t['ordered']==0 or t['serial_started']+t['mix_started']>0
        assert s['checked_prepaid']==r['gpu_us'] and r['N']==r['completed'] and r['peak']<=26000
        assert s['ids_all']<=96561068*r['N'] and r['gpu_us']<=3068456*r['N']
        if a.startswith('off_'):
            assert s.get('mixed_us',0)==0 and s.get('actual_extra',0)==0 and t['mix_started']==0
            ref=out[a[4:]]  # The anonymous visit indices change the raw acquisition digest.
            for f in ('N','turns','digest','timing'):assert ref['row'][f]==r[f]
            assert set(x['mask'])==set(ref['mask'])
        else:
            ref=prev[a]
            for f in ('detail','diag','mask','why'):assert x[f]==ref[f],(name,a,f)
            for f in ('N','turns','timing','A','D','A_drain','gen','gen_ok','loss','gpu_us','peak','mean_mem','wait99'):
                assert r[f]==ref['row'][f],(name,a,f)
            for f in ('ids_all','actual_extra','front_pause','solo_us','meter_useful','served'):
                assert s.get(f)==ref['seal'].get(f),(name,a,f)
    off={a:{h:x[h] for h in ('row','seal','detail','diag','mask')} for a,x in out.items() if a.startswith('off_')}
    for x in off.values():x['seal'].pop('sched_us',None)
    obj=dict(code=digest,source=sha(C/name),counts=counts,off=off)
    with target.open('xb')as f:f.write(gzip.compress(json.dumps(obj,separators=(',',':'),sort_keys=True).encode(),mtime=0))
def lower():
    if os.name=='nt':
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--one',action='store_true')
    p.add_argument('--dest',type=Path,required=True)
    opt=p.parse_args()
    jobs=json.loads((C/'lock.json').read_bytes())['tasks']
    if opt.one:jobs=[next(z for z in jobs if z[0]['seed']==928700018 and z[1]==4)]
    opt.dest.mkdir(exist_ok=True,parents=True)
    jobs=[(j,k,opt.dest) for j,k in jobs]
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=opt.workers,initializer=lower)as pool:
        for i,_ in enumerate(pool.map(job,jobs)):
            if (i+1)%4==0 or i+1==len(jobs):print(i+1,len(jobs),round(time.monotonic()-start,2),flush=True)
