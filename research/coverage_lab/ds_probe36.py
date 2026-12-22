"""Read-only counters on the existing receiver-bound high load replay."""
from pathlib import Path
import os,sys,time,json,hashlib,collections,datetime,inspect
from concurrent.futures import ProcessPoolExecutor,as_completed
BASE=Path(__file__).resolve().parent
ARCH=BASE.parent/'capacity'
sys.path.insert(0,str(ARCH))
import transfer as t
Counter=collections.Counter
def getcells():
    return [a for a in json.loads((ARCH/'transfer-lock.json').read_bytes())['cells'] if a[1]==50]
def slots(sim,src):
    return sum(max(0,sim.free(h,True)//12512) for h in sim.live.values() if h.id!=src and h.present and not h.leaving)
def monitor(parent):
    class Probe(parent):
        def attach_group(self):
            super().attach_group()
            self.auditlogs=[];self.latest={};self.lastdrop={};self.hist=Counter()
        def enqueue(self,h,j):
            if j.kind=='call':
                s=self.S[j.sid];end=s.ctx+j.n
                cur=(self.now-self.W['t_start'])//30
                left=30*self.W['work_frac']*len(self.live)-self.budget_use.get(int(cur),0.)
                mem=self.P['limit']*len(self.live)*self.g.cap-self.mass
                fresh=s.sb is None
                why='try'
                if self.admit_q:why='pending_admission'
                elif s.sb_busy or s.rec is not None or s.host!=h.id or h.leaving or s.state!='queued':why='busy'
                elif fresh and self.credit<1:why='credit'
                elif end-s.sb_len+512*int(fresh)>mem:why='memory'
                elif sum(max(0,b-max(a,s.sb_len))for a,b in self.spans.get(s.id,()))*self.rate>self.threshold:why='chain'
                elif self.bill_older(s,end)>left:why='work'
                full=s.sb_len
                self.latest[s.id]=(s.k,why)
                res=super().enqueue(h,j)
                if s.sb is not None:why='existing'if not fresh else 'created'
                elif why=='try':why='no_seat' if not slots(self,s.host)else 'other'
                self.latest[s.id]=(s.k,why)
                if self.scoring():self.hist[why]+=1
                return res
            return super().enqueue(h,j)
        def drop_sb(self,s):
            if s.sb is not None:
                caller=sys._getframe(1).f_code.co_name
                self.lastdrop[s.id]=[s.k,caller,int(s.sb_len>0)]
            return super().drop_sb(s)
        def session_lost(self,s,h):
            if self.scoring():
                a=self.latest.get(s.id,(-1,'none'))
                self.auditlogs.append(dict(host=h.id,sid=s.id,k=s.k,gen=s.state=='gen',state=s.state,
                    slack=self.admission_slack(s) if s.state=='gen' else None,
                    seat=slots(self,h.id),inqueue=len(self.admit_q),held=s.sb is not None,prefix=s.sb_len,
                    why=a[1] if a[0]==s.k else 'other_call',previous=self.lastdrop.get(s.id)))
            return super().session_lost(s,h)
        def summary(self,*args):
            z=super().summary(*args)
            byevent={(e['host'],r['sid']):r for e in z['exits_detail']for r in e['loss']}
            assert len(byevent)==len(self.auditlogs)==z['loss']
            for a in self.auditlogs:
                r=byevent[a['host'],a['sid']]
                assert a['k']==r['k']and a['gen']==(r['at_loss']=='gen')
                a.update({k:r[k] for k in ('hold','usable','promoted','within')})
            z['auditlogs']=self.auditlogs;z['counts_why']=dict(self.hist)
            return z
    return Probe
def execute(j,rate,g,method,b,scores,make,ref=None):
    with t.patch.object(t.decision,'scores',lambda seed:scores):
        p=make(j,method,g)
        z=t.d.runone(j,b,'base.full',monitor(p))
    assert z['N']==len(b[7]) and z['digest']==b[-1]
    t.check(z,z if ref is None else ref,g)
    row=t.tidy(j,z,method,g,'transfer')
    ev=[[len(ex['loss']),sum(int(r['within'])for r in ex['loss'])]for ex in z['exits_detail']]
    if method in t.METHODS:
        hist=json.loads((ARCH/'confirm'/f"{j['seed']}-{rate}-{g}.json").read_bytes())
        i=next(i for i,r in enumerate(hist['rows'])if r['method']==method)
        for k in ('digest','timing_digest','N','A','D','E','onsite','loss','within','first_wait','first_solo','peak','exits','exposed_exits','charged_network_gb','total_work_h','R','gen','full','promoted'):
            assert row[k]==hist['rows'][i][k],(method,k,row[k],hist['rows'][i][k])
        assert ev==hist['exits'][i]
    row.update(U=z['U'],F=z['F'],rate=rate,**{k:z.get(k,0)for k in ['serial_reserve_h','historical_sb','historical_rec']})
    return dict(row=row,events=ev,losses=z['auditlogs'],counts=z['counts_why'],policy=z.get('policy',{})),z
def write(p,obj):
    data=json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if p.exists(): assert p.read_bytes()==data
    else:
        f=p.with_suffix('.part');f.write_bytes(data);f.replace(p)
def observe(cell):
    j=cell[0]
    f=BASE/'probe'/f"{j['seed']}.json"
    if f.exists():return
    b,sc,_=t.workload(j,100)
    result,_=execute(j,100,'m20','retire',b,sc,t.candidate)
    write(f,result)
def pool(func,work,n):
    start=time.perf_counter()
    with ProcessPoolExecutor(n)as p:
        for i,f in enumerate(as_completed([p.submit(func,t)for t in work]),1):
            f.result()
            print(i,len(work),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    (BASE/'probe').mkdir(exist_ok=True)
    work=getcells();assert len(work)==36
    write(BASE/'probe-plan.json',dict(source=t.sha(ARCH/'transfer-lock.json'),jobs=[q[0]for q in work],code=t.sha(Path(__file__)),mode='100 m20; unchanged retire; existing predetermined 12 schedules/site, all costs and exits must match'))
    pool(observe,work,int(sys.argv[1]))

