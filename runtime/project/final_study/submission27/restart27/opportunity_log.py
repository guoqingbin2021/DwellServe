from ds_compare import *
import audit_loan
def fallback(parent,job,mode):
    class Warmup(parent):
        def start_recovery(self,s,urgent):
            if mode=='off' or s.host is not None or not s.hit or s.sb is not None or s.rec is not None or s.ctx<=0:
                return super().start_recovery(s,urgent)
            if s.state=='intr' and mode=='think':return super().start_recovery(s,urgent)
            if s.state=='intr':
                if s.id not in self.since:return super().start_recovery(s,urgent)
                need=self.since[s.id]+TURN+EXTRA
                slack=self.admission_slack(s)-(self.now-s.stall_t)
                if billed(s.ctx,0)>slack:return super().start_recovery(s,urgent)
            elif s.state=='think' and not s.pend:need=s.ctx+EXTRA;slack=math.inf
            else:return super().start_recovery(s,urgent)
            if not s.ctx+EXTRA<=need<=FULL:return super().start_recovery(s,urgent)
            best=None
            for h in self.live.values():
                if not h.present or h.leaving or h.gone or s.id in h.sb or s.id in h.prim:continue
                if len(h.prim)<2 and self.free(h,True)>=FULL+512:return super().start_recovery(s,urgent)
                if len(h.prim)!=2 or not elastic.fits(h,s.id,need) or self.free(h,False)<need:continue
                latency=self.queue(h)+(concurrent(s.ctx) if h.ngen else billed(s.ctx))
                if latency>slack:continue
                key=(latency,self.p(h),h.id)
                if best is None or key<best:best=key
            if best is None:return super().start_recovery(s,urgent)
            h=self.H[best[-1]]
            assert s.id not in self.incoming and s.kv==0
            self.incoming[s.id]=need;self.rebuilding=(h.id,s.id)
            try:self.reserve(h,s,need)
            finally:del self.incoming[s.id];self.rebuilding=None
            s.rec=s.host=h.id
            dl=self.now if urgent else self.now+self.pred_gap(s)
            self.seal['scratch_'+s.state]+=1
            self.enqueue(h,job(s.id,"rec",s.ctx,0,dl,self.nseq(),s.epoch))
    return Warmup

def run(t):
    j,k,arms,folder,tag=t
    file=P/folder/f"{j['seed']}-{k}.gz"
    if file.exists():assert d.read(file)['tag']==tag;return
    if folder.startswith('repeat'):
        raw,_=page.new.fresh(j);b,_=d.thin(j,raw,k)
        h=d.mod.refresh(j,[(g,t,None,m,u)for g,t,end,m,u in b[3]])
        src=d.read(P.parent/'target27/memory'/file.name)['rows']
    else:
        b,h=d.stage(j,'dev',k)
        src=d.read(P.parent/'target27/origin'/file.name)['rows']
    pred=page.checked(j,b,h)
    rows={};ref=None
    with clocks(b),patch.object(d.base,"trace",audit_loan.trace):
        for arm in arms:
            audit={};flags={}
            def make():return d.watch(fallback(controller(j,arm.split('-')[0],pred,flags),b[0].Job,arm.split('-')[1]),audit)
            x,z=d.simulate(j,b,h,'base',arm,ref,make)
            if ref is None:ref=z
            old=next(iter(src.values()))['row']
            for key in ['N','turns','digest','timing']:assert x['row'][key]==old[key],key
            assert len(flags)==x['row']['N']
            for i,key in enumerate(('A','D','A_drain','all_D')):
                assert sum(bool(v&(1<<i))for v in flags.values())==x['row'][key],(i,key)
            x.update(seal=z['seal'],audit=audit,mask=flags)
            rows[arm]=x
    v.emit(file,dict(tag=tag,rows=rows))
def launch(folder,arms,n):
    gridcheck()
    q=P/folder;q.mkdir(exist_ok=True)
    jobs=[(j,k)for k in [8,4]for j in d.panel()]
    if folder.startswith('repeat'):
        selected={(j['site'],j['day']) for j in d.panel()}
        jobs=[(j,k)for k in [8,4]for phase,j in page.new.heldout()if (j['site'],j['day'])in selected]
    if folder.startswith('tmp'):jobs=jobs[:1]
    path=q/'lock.json'
    v.stable(path,dict(arms=arms,tasks=jobs,sources={f:v.digest(P/f)for f in ['profile.json','fast.py','loan.py','durable.py','sealed.py','boundary.py','renew.py','fixed_batch.py','rates.py','ds_rates.py','duration.py','audit_loan.py','ds_compare.py','rates.json','fixed_batch.json','cross.json',Path(__file__).name]}))
    seq=[(j,k,arms,folder,v.digest(path))for j,k in jobs]
    if n==1:
        for a in seq:run(a)
    else:v.pool(run,seq,n)
if __name__=='__main__':launch(sys.argv[1],sys.argv[3:],int(sys.argv[2]))
