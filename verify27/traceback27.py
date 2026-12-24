"""Reapply frozen decisions to observed completions. No GPU. Diagnostics never drive a measured trial."""
import inspect,hashlib,sys,json,collections,math
from pathlib import Path
from contextlib import ExitStack
import pandas as pd, numpy as np
import rounds as engine
from rounds import Clock,Q,read
from timing import sha,load
from post import csv
from unittest.mock import patch

def instrument(repaired=False):
    from retry import fixed_source
    # Keep the original driver and policy sources intact. Replace just the clock reads.
    src=fixed_source() if repaired else inspect.getsource(engine.run)
    for a,b in [('now=dev.now()','now=dev.read()'),('fault=dev.now()','fault=dev.cut()'),
        ('start=dev.now()','start=dev.begin_round()'),('end=dev.now()','end=dev.end_round()'),
        ('            verify(sim)\n            commands=','            dev.inspect_queue(sim,now,fault)\n            verify(sim)\n            commands='),
        ('        verify(sim)\n        for i,x in lost.items()', '        verify(sim)\n        dev.finish(sim)\n        for i,x in lost.items()')]:
        assert src.count(a)==1,a
        src=src.replace(a,b)
    env=vars(engine).copy()
    exec(compile(src,'<clock injection>','exec'),env)
    return env['run']
run=instrument();rerun=instrument(True)
def offers(d):return [tuple(x[2:6])for x in d['events']if x[1]=='offer'and x[7]]
def times(d):return {int(k):t[0]for k,t in d['stamps'].items()}
def conv(x):return json.loads(json.dumps(x))
class Trace(Clock):
    def __init__(self,d,restore=False,upper=False,slacks=None):
        self.d=d;self.restore=restore;self.upper=upper;self.slacks=slacks
        self.i=0;self.killed=False;self.rows=d['rounds'];self.cut_at=d['cut'];self.notice=self.cut_at+d['kill']['detection']
        self.which={};self.first_after=None;self.requests=[]
        self.ticks=[];self.probes=[];self.approvals=[];self.times=[];self.counter=0
        self.tries=collections.Counter();self.retry=collections.Counter();self.removed={};self.matches=[]
        self.queue=[];self.before=[];self.stop=False;self.retry_at=6
        for t,*_ in d['ticks']:
            j=next(k for k,r in enumerate(self.rows) if t<=r[0]+1e-8)
            self.which[j]=t
        self.stack=ExitStack()
    def prime(self,sim,loc):
        p,_=super().prime(sim,loc)
        for i in loc:p[i]['initial'],p[i]['total']=self.d['setup_times'][str(i)]
        assert conv(loc)==self.d['initial']
        self.sim=sim
        self.hooks(sim)
        return p,self.d['setup']
    def hosts(self):
        return {h.id:dict(primary=h.prim.copy(),sb=h.sb.copy(),free=26000-sum(h.prim.values()),immediate=26000-sum(h.prim.values())-sum(h.sb.values()),active=h.ngen,leaving=h.leaving,
            q=[[j.kind,j.sid]for j in h.q])for h in self.sim.live.values()}
    def hooks(self,s):
        def hook(n,fn):
            old=getattr(s,n)
            self.stack.enter_context(patch.object(s,n,lambda *a,**kw:fn(old,*a,**kw)))
        def drop(old,u):
            if self.killed and u.sb is not None:
                h=s.H[u.sb]
                self.removed[u.id]=dict(when=s.now-s.zero-self.d['setup']-self.cut_at,hid=h.id,held=u.sb_len,host=self.hosts().get(h.id),
                    routing=s.routing,claim=s.claim,cold=s.cold,need=s.bud(u,u.ctx+512),available=s.free(h,True),
                    stack='/'.join(f.function for f in inspect.stack(context=0)[2:9]))
            return old(u)
        def start(old,u,*a,**kw):
            if self.killed:self.tries[u.id]+=1
            return old(u,*a,**kw)
        def pick(old,u,need,*a,**kw):
            v=old(u,need,*a,**kw)
            if self.killed:
                self.requests.append(dict(session=u.id,elapsed=s.now-s.zero-self.d['setup']-self.cut_at,need=need,
                    limits=[(h.id,s.free(h,True),len(h.prim),26000-sum(h.prim.values()))for h in s.live.values()],chosen=None if v is None else v.id))
            return v
        def close(old,*args):
            self.before=self.hosts()
            self.order=[u.id for u,_ in s.pending]
            self.incoming={u.id:[u.sb,u.sb_len,u.ctx,s.since.get(u.id),s.admission_slack(u)]for u,_ in s.pending}
            result=old(*args)
            self.after=self.hosts()
            return result
        def opt(old):
            probe=[]
            for u in s.S.values():
                if u.state=='gen':
                    t=s.calls[s.index[u.id,u.k]]
                    a=s.admission_slack(u)
                    probe.append([u.id,t[2],t[4],int((s.now-u.gen_start)/s.steps[u.id]),math.floor((a-max(s.delays))/.02)])
            st=len(s.record)
            if not self.ticks and self.slacks is not None:
                # Diagnostic substitution at a single decision. Stop immediately.
                raw=s.admission_slack
                with patch.object(s,'admission_slack',lambda u:raw(u)+s.calls[s.index[u.id,u.k]][2]-self.slacks[u.id]):
                    old()
                self.probes=[tuple(e[2:6])for e in s.record[st:]if e[1]=='offer'and e[7]]
                raise Probe
            z=old()
            self.ticks.append((probe,[tuple(e[2:6])for e in s.record[st:]if e[1]=='offer'and e[7]]))
            return z
        def drain(old,*a,**k):
            for kind,i in s.admit_q:
                if kind=='rec':self.retry[i]+=1
            return old(*a,**k)
        hook('drop_sb',drop);hook('start_recovery',start);hook('pick_host',pick);hook('on_window_close',close);hook('optimise',opt);hook('drain_admit',drain)
        import rescue
        assign=rescue.assignment
        def match(n,ids,edges):
            v=assign(n,ids,edges)
            self.matches.append(dict(candidates=[(self.order[i],h,w,p)for (i,h),(w,p)in edges.items()],chosen=[(self.order[i],h)for i,h in v.items()]))
            return v
        self.stack.enter_context(patch.object(rescue,'assignment',match))
    def read(self):
        if self.i>=len(self.rows):return max(self.rows[-1][1],self.cut_at+5.00001)
        if self.rows[self.i][0]>=self.cut_at and not self.killed:return self.cut_at
        if self.killed:
            if self.first_after is None:self.first_after=self.i
            # The repaired driver records its exact retry observation times.
            for clock,_,_ in self.d.get('rechecks',[]):
                if self.rows[self.i-1][1]<=clock<=self.rows[self.i][0]:return clock
            return self.rows[self.i][0] if self.upper else max(self.rows[self.i-1][1],self.notice)
        if self.i in self.which:return self.which[self.i]
        return self.rows[self.i-1][1]if self.i else 0.
    def cut(self):return self.cut_at
    def kill(self,h):
        self.killed=True;self.failed=h
        return self.d['kill']
    def begin_round(self):return self.rows[self.i][0]
    def end_round(self):
        self.i+=1
        return self.rows[self.i-1][1]
    def inspect_queue(self,s,now,fault):
        if fault is None:return
        if s.admit_q:self.queue.append([now-fault,list(s.admit_q),self.hosts()])
        if self.restore and now>=self.retry_at:
            if s.admit_q:s.drain_admit()
            self.retry_at=math.floor(now)+1
    def finish(self,s):
        self.endqueue=list(s.admit_q);self.endhosts=self.hosts()
    def round(self,commands):
        begin,end,rows=self.rows[self.i]
        actual=[[hid,conv(d['layout']),[t[0] for t in d['active']],{k:v for k,v in d['task'].items()if k!='ids'}if 'task'in d else None] for hid,d in commands.items()]
        expect=[v[:4]for v in rows]
        assert actual==expect,(self.i,actual,expect)
        y=super().round(commands)
        with_work=[]
        for h,la,active,q,obs in rows:
            dt=y[h]['time'];actual=obs['time']
            with_work.append('foreground' if not q else ('mixed'if q['mix']else q['kind']))
        phase='decode' if all(w=='foreground'for w in with_work)else next(w for w in with_work if w!='foreground')
        mx=max(x[4]['time']for x in rows)
        self.times.append(dict(round=self.i,kind=phase,after=int(self.killed),wall=end-begin,measured=mx,modeled=max(.001,max(r['time']for r in y.values())),barrier=end-begin-mx))
        return y
    def run(self):
        with self.stack:
            try:r=(rerun if "rechecks" in self.d else run)(self.d['job'],self)
            except Probe:return self
        if 'rechecks' in self.d:assert conv(r['rechecks'])==self.d['rechecks'] and conv(r['waiting'])==self.d['waiting']
        assert self.i==len(self.rows)
        assert offers(r)==offers(self.d)
        for k in ('initial','exposed','stamps','transfers','pledge','bytes','shutdown'):assert conv(r[k])==self.d[k],k
        assert [t[1:]for t in r['events']]==[t[1:]for t in self.d['events']]
        for i,z in r['loss'].items():
            expected=self.d['loss'][str(i)]
            assert z==expected,(z,expected)
        return self
class Probe(Exception):pass
def test(i):
    m,a=[read(Q/f'{folder}/{i:02d}.gz') for folder in ['dry01','hardware']]
    x,y=[Trace(v).run() for v in [m,a]]
    yy=Trace(a,upper=True).run()
    z=Trace(a,restore=True).run()
    print('callbacks',len(y.times),'ticks',x.ticks[0],y.ticks[0])
    print('swap',Trace(a,slacks=times(m)).run().probes,Trace(m,slacks=times(a)).run().probes)
    print('in',y.incoming,'dispatch',y.matches,'removed',y.removed)
    print('queue',y.endqueue,'tries',y.tries,'retries',y.retry,z.retry,'requests',z.requests[:3])
if __name__=='__main__':test(int(sys.argv[1]))
