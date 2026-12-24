"""Maintain an extendable backup across committed turns under the existing serial and packet contracts."""
from common import *
FIRST=['carry','retire','room']
def maintained(parent,always,release,room):
    class Controller(parent):
        def attach_group(self):
            super().attach_group()
            self.effort=Counter()
            self.early=not (always or room)
        def optimise(self):
            if release:
                for s in self.active.values():
                    if s.sb is None or s.sb_busy or not touch(self,s):continue
                    if gap(self,s)*self.rate<=self.threshold:continue
                    if self.scoring():self.effort.update(released=1,released_slots=self.H[s.sb].sb[s.id])
                    self.drop_sb(s)
            return super().optimise()
        def rank_receiver(self,h,s,hp,amt):
            if not room or s.sb is not None:
                return (h.ngen,len(h.prim),len(h.sb),self.queue(h),self.risk(h,[30.]),h.id)
            # Largest common growth amount accommodating all current backups on this card.
            k=self.free(h,True)//(self.W['agent_ctx_cap']+512)
            peers=sum(self.S[i].host==hp.id for i in h.sb)
            g=(self.free(h,False)-amt)//(1+len(h.sb))
            return (peers>=k,-g,h.ngen,self.queue(h),self.risk(h,[30.]),h.id)
        def enqueue(self,h,j):
            ans=super().enqueue(h,j)
            if self.early or j.kind!='call'or self.admit_q:return ans
            s=self.S[j.sid]
            if s.sb_busy or s.rec is not None or s.host!=h.id or h.leaving or s.state!='queued':return ans
            assert j.p0==s.ctx and j.n==s.calls[s.k][0]
            q=self.now-s.call_t+(mixed(j.n,s.ctx)if h.ngen else self.g.t_replay(j.n,s.ctx))
            short=q+min(self.delays)+self.rate>self.W['slo']
            if short and not always:return ans
            mem,work,credit=self.inputs()
            new=s.sb is None;start=s.ctx;end=start+j.n
            amt=end-s.sb_len+512*int(new)
            if (new and not credit) or amt>mem or self.price(s,end)>work:return ans
            try:
                s.ctx=end
                opts=(r for r in self.hosts(s,end) if self.site!='synthetic'or r.gar!=h.gar)
                dest=min(opts,key=lambda r:self.rank_receiver(r,s,h,amt),default=None)
                if dest is not None and self.commit(s,dest,end):
                    self.c['early_issued']+=1
                    self.c['early_new']+=int(new)
                    if short and self.scoring():self.effort.update(continued=1,created=int(new))
            finally:s.ctx=start
            return ans
        def summary(self,*args):
            z=super().summary(*args);z['changes']=dict(self.effort)
            return z
    return Controller
def rule(j,mode):
    assert mode in FIRST
    return maintained(strategy(j,'duration'),True,mode!='carry',mode=='room')
def execute(j,mode,policy):
    p=P/'results'/f"{j['seed']}-{mode}.json.gz"
    if p.exists():return
    z=simulate(j,lambda v:policy(v,mode))
    z.update(variant=mode)
    persist(p,z)
def result(j,mode):
    f=P/'results'/f"{j['seed']}-{mode}.json.gz"
    return read(f)if f.exists() else ref(j,mode)
def trial(arg):execute(*arg,rule)
def freeze(name,files,arms,design):
    p=P/(name+'.json')
    provenance=[PR/n for n in ('cohort.json','duration.json','later.json','calibration.json','decision.py','duration.py','setup_local.py','run_marginal.py','paired_choice.py')]
    if name=='maintain':
        provenance+=[PR/('results'if phase(j)=='original'else 'later')/f"{j['seed']}-duration.json.gz"for j in alljobs()]
        provenance+=[P.parent/n for n in ('online.py','history_chain.py','continuity.py','resident_route.py','stream_frontier.py','live_check.py','deadline_handoff/bridge.py','deadline_handoff/cadence.py','deadline_handoff/paused.py','factor.py','journal.py','service.py','coverage.py','continuity_menu.py')]
    paths=provenance+[P/x for x in files]
    cfg=dict(files={x.relative_to(P.parent).as_posix():sha(x) for x in paths},arms=arms,design=design,jobs=alljobs())
    if not p.exists():
        with p.open('x',encoding='utf8')as f:json.dump(cfg,f,sort_keys=True)
    assert cfg==json.loads(p.read_bytes())
    print(p.name,sha(p),flush=True)
    (P/'results').mkdir(exist_ok=True)
def overview(modes):
    a=[]
    for j in alljobs():
        for m in modes:
            z=result(j,m)
            gen=z['interruptions']
            a.append(dict(**marks(j),mode=m,**{k:z[k]for k in ['N','D','A','E','F','U','exits','exposed_exits','onsite','within','loss','mean_mem','charged_network_gb','R','total_work_h']},
               gpu=z['total_work_h']+z['R'],gen=len(gen),ok=sum(i['within']for i in gen),full=sum(i['committed']==i['p']for i in gen)))
    x=pd.DataFrame(a).groupby(['panel','mode']).sum(numeric_only=True)
    x['exitpct']=100*x.onsite/x.exposed_exits;x['mean_mem']/=[24 if k[0]=='later'else 156 for k in x.index]
    print(x[['D','A','U','E','loss','within','exitpct','gen','ok','full','mean_mem','gpu','charged_network_gb']].round(2).to_string())
if __name__=='__main__':
    freeze('maintain',['common.py','maintain.py','diagnose_chain.py','faults.csv','status.csv'],FIRST,
        'Development only. Compare carry (keep offering eligible committed input beyond current-call slack), retire (also release nonbusy blocked replicas), room (also choose new replicas by promotion conflicts and max common growth). Same admission, service and resource limits. Require improved D and per-exit timely rate vs duration with no supported A penalty for a recovery claim. Preserve all cases. Analyze days by panel separately and seven-day sensitivity, simultaneous D, A and per-exit intervals. No independent validation or cloud.')
    if 'report'not in sys.argv:launch(trial,[(j,m)for j in alljobs()for m in FIRST],25)
    overview(['duration']+FIRST)
