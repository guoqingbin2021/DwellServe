"""Instrument only. Validate all replayed decisions' observable outcomes against both frozen policies."""
import os,sys,json,gzip,collections,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from plan import R,save,sha
ARCH=R.parent/'freeze27/github'
sys.path.insert(0,str(ARCH/'runtime/project/final_study/submission27/freeze27'))
import replay_day as rd
C=ARCH/'evidence/panel'
ARMS=['keep_joint_marg','both_load_marg']
ORIGINAL=rd.build
def snapshot(h,s):
    return dict(card=h.id,present=bool(h.present and not h.gone and not h.leaving),
        other=sum(h.prim.values())-h.prim.get(s.id,0),standby=sum(h.sb.values())-h.sb.get(s.id,0),
        tenants=len(h.prim.keys()-{s.id}),gens=h.ngen,owner=s.id in h.prim)
def observer(parent,records):
    class Observe(parent):
        def attach_group(self):
            super().attach_group()
            self.obs={};self.obslast={};self.obscommits={};self.obsissued=collections.Counter()
        def issue_call(self,s):
            if s.calls[s.k][3]:
                self.obs.pop(s.id,None);self.obslast.pop(s.id,None)
                self.obscommits.pop(s.id,None);self.obsissued[s.id]=0
            return super().issue_call(s)
        def commit(self,s,h,p):
            before=self.gpu_us
            ok=super().commit(s,h,p)
            if ok:
                self.obs[s.id]=max(p,self.obs.get(s.id,0))
                self.obsissued[s.id]+=self.gpu_us-before
                self.obscommits[s.id]=dict(when=self.now,k=s.k,to=h.id,n=p)
            return ok
        def drop_sb(self,s):
            if s.sb is None:return super().drop_sb(s)
            h=self.H[s.sb];a=snapshot(h,s)
            rec=dict(when=self.now,k=s.k,state=s.state,prefix=s.sb_len,building=s.sb_busy,ctx=s.ctx,
                reservation=h.sb.get(s.id),origin=s.host,card=a,at_spent=self.obsissued[s.id])
            ok=super().drop_sb(s)
            rec['reason']=self.drops.get(s.id)
            self.obslast[s.id]=rec
            return ok
        def session_lost(self,s,h):
            if self.scoring() and s.state=='gen':
                assert self.highmarks[s.id]==self.obs.get(s.id,0)
                last=self.obslast.get(s.id);where=None
                if last:where=snapshot(self.H[last['card']['card']],s)
                records.append(dict(event=[h.id,s.id,s.k],moment=self.now,active=s.sb,ack=s.sb_len,spent=self.obsissued[s.id],
                    last=last,where=where,lastpaid=self.obscommits.get(s.id),maxpaid=self.highmarks[s.id],
                    need=self.since[s.id]+3512 if s.id in self.since else None,budget=.2*26000*len(self.live),
                    occupied=self.mass,room=self.credit_n*3068456-self.gpu_us))
            return super().session_lost(s,h)
    return Observe
def job(jk):
    import tempfile
    j,k=jk;name=f"{j['seed']}-{k}-20.gz"
    out=R/'ledger'/name
    if out.is_file():return
    raw=rd.d.read(C/name)['rows']
    traces={a:[] for a in ARMS}
    def build(j,a,pred):return observer(ORIGINAL(j,a,pred),traces[a])
    with patch.object(rd,'build',build),tempfile.TemporaryDirectory()as d:
        rd.run((j,k,ARMS,d,'probe'))
        data=rd.d.read(Path(d)/name)['rows']
    for a in ARMS:
        ref=raw[a]
        row=data[a]
        assert ref['mask']==row['mask'] and ref['detail']==row['detail'] and ref['diag']==row['diag'],name
        for f in ['N','A','D','within','gen','gen_ok','loss','gpu_us','wait1','wait99','A_drain','peak']:
            assert ref['row'][f]==row['row'][f],(f,name)
        for f in ('ids_all','actual_extra','mixed_us','solo_us','front_pause','checked_prepaid'):
            assert ref['seal'].get(f)==row['seal'].get(f),(f,name)
        assert len(traces[a])==ref['row']['gen']
        for obs,(i,t,h,p,q,r) in zip(traces[a],ref['diag']):
            assert obs['event']==[h,i,t] and obs['maxpaid']==p and obs['ack']==q
    record=dict(source=sha(C/name),code=sha(Path(__file__)),trace=traces)
    with out.open('xb')as f:f.write(gzip.compress(json.dumps(record,separators=(',',':')).encode(),mtime=0))
def lower():
    if os.name=='nt':
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
if __name__=='__main__':
    jobs=json.loads((C/'lock.json').read_bytes())['tasks']
    (R/'ledger').mkdir(exist_ok=True)
    if sys.argv[1]=='trial':
        job(next(z for z in jobs if z[0]['seed']==928700018 and z[1]==4));print('pass')
    else:
        start=time.monotonic()
        with ProcessPoolExecutor(max_workers=int(sys.argv[1]),initializer=lower)as pool:
            for i,_ in enumerate(pool.map(job,jobs)):
                if (i+1)%5==0 or i+1==len(jobs):print(i+1,len(jobs),round(time.monotonic()-start,2),flush=True)
