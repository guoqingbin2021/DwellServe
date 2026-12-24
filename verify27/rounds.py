"""Frozen controller with real or clocked GPU round completions. Not an asynchronous pool."""
from controlled import *
from post import csv
from pathlib import Path
import numpy as np
from panel import ftrack
def floor(n):return n//128*128
def verify(sim):
    for h in sim.live.values():
        assert not set(h.prim).intersection(h.sb)
        assert sum(h.prim.values())+sum(h.sb.values())<=26000
    assert sim.mass==sum(sum(h.sb.values())for h in sim.live.values())
    assert sim.mass<=len(sim.live)*5200
    assert sim.gpu_us==sim.seal['checked_prepaid']<=3068456*sim.credit_n
def claims(h):
    return dict(h.prim,**{})|h.sb
def stepjob(sim,h,history,cut):
    active=[s.id for s in sim.residents(h)]
    assert len(active)==h.ngen
    q=sim.pick(h) if h.q else None
    if q and q.kind=='sb' and cut:q=None
    mix=False
    if q and q.seq in sim.booked:
        if not active:q=None
        else:mix=True
    d=dict(layout=claims(h),active=[(i,len(history[i])-1,history[i][-1])for i in active])
    if q:
        h.q.remove(q);h.run=q
        i=q.sid
        start=q.p0+q.done;end=min(q.p0+q.n,start+(124 if mix else 1024))
        real=start if mix else floor(start)
        last=end==q.p0+q.n
        assert end<=len(history[i]),(end,len(history[i]),q.kind,i)
        d['task']=dict(sid=i,kind=q.kind,start=start,actual=real,end=end,mix=mix,ids=history[i][real:end],last=last)
    return d
class Clock:
    real=False
    def prime(self,sim,loc):
        self.begin=time.perf_counter()
        p={}
        for i in loc:
            c=length(i)-640
            p[i]=dict(ids=[i+1]*(c+128+512),initial=rd.billed(c,0),total=rd.billed(c,0)+128*rd.batched(1,c))
        return p,max(sum(p[i]['total']for i,u in loc.items()if u==k)for k in range(3))
    def go(self):self.t=0
    def now(self):return self.t
    def kill(self,h):
        self.t+=.28
        return dict(detection=.28,exitcode=-1)
    def round(self,commands):
        traces={}
        for device,d in commands.items():
            a=d['active'];q=d.get('task')
            tm=rd.batched(len(a),max(v[1]for v in a)) if a else 0
            if q:
                p=q['start'];n=q['end']-p
                tm+=(ftrack.increment(p,124) if q['mix'] else (rd.concurrent if a else rd.billed)(n,p))
            traces[device]=dict(time=tm,decoded=[[v[0],1]for v in a],first=(1 if q and q['kind']!='sb' and q['last'] else None))
        self.t+=max(.001,max(x['time']for x in traces.values()))
        return traces
    def validate(self,g,h):return {}
def run(job,dev):
    with setup(job)as sim:
        for i in sim.S:sim.on_sarr(i,None)
        verify(sim)
        loc={i:s.host for i,s in sim.S.items()}
        assert all(u is not None for u in loc.values())
        init,elapsed=dev.prime(sim,loc)
        history={i:r['ids'][:]for i,r in init.items()}
        # Synchronize after the already committed first turn.
        for h in sim.live.values():
            while h.q:
                j=h.q.pop(0);assert j.kind=='call'
                h.run=j;sim.now=sim.zero+init[j.sid]['initial']
                sim.on_chunk(h.id,(j,j.n))
        sim.now=sim.zero+elapsed
        for i,s in sim.S.items():
            s.gen_end=sim.now
            sim.on_gend(i,s.epoch)
        assert all(s.state=='think' and s.k==1 for s in sim.S.values())
        sim.ev.clear();t0=sim.now;dev.go()
        for i,s in sim.S.items():sim.on_call(i,s.epoch)
        tick=1;stamps={i:[]for i in sim.S};fault=None;lost={};kill={};track=[];ticks=[];exits=[];sends=[]
        base={i:len(u)for i,u in history.items()}
        def ages():
            for i,s in sim.S.items():
                if s.state!='gen':continue
                n=len(stamps[i])-(lost[i]['n'] if i in lost else 0)
                if i in lost and n==0:continue
                dt=sim.steps.get(i,.045)
                s.gen_start=sim.now-(n+.01)*dt
                s.gen_end=s.gen_start+dt*s.gen_o
                assert n<s.gen_o,(i,n,s.gen_o)
        def pending():
            return [e for e in sim.ev if e[2] not in ('gend','call','tick')]
        while True:
            if len(track)>470:raise RuntimeError('stalled controller')
            now=dev.now();sim.now=t0+now
            if fault is not None and (now-fault>=5 or all(len(stamps[i])>=x['n']+8 for i,x in lost.items())):break
            if fault is None and now>=5:
                h=sim.H[job['failed']]
                ages()
                for i in sorted(h.prim):
                    s=sim.S[i]
                    exits.append([i,s.state,s.host,s.sb,s.sb_len])
                    if s.state=='gen':
                        lost[i]=dict(n=len(stamps[i]),dest=s.sb,ack=s.sb_len,ttft=stamps[i][0],ctx=len(history[i]))
                fault=dev.now()
                kill=dev.kill(h.id)
                sim.now=t0+fault;ages()
                sim.lags[h.id]=kill['detection']
                sim.on_hdep(h.id,None)
                for i,x in lost.items():assert sim.S[i].ctx==x['ctx'],(i,sim.S[i].ctx,x['ctx'])
                continue
            if fault is not None:
                while pending() and min(pending())[0]<=sim.now+1.e-8:
                    e=min(pending());sim.ev.remove(e)
                    t,_,kind,a,b=e
                    getattr(sim,'on_'+kind)(a,b)
            elif now>=tick:
                ages()
                begin=time.perf_counter()
                sim.optimise()
                dur=time.perf_counter()-begin
                ticks.append([now,dur,sim.gpu_us,sim.mass])
                tick=math.floor(now)+1
            verify(sim)
            commands={h.id:stepjob(sim,h,history,fault is not None)for h in sim.live.values()}
            start=dev.now()
            obs=dev.round(commands)
            end=dev.now()
            sim.now=t0+end
            rows=[]
            for hid,d in commands.items():
                h=sim.H[hid];u=obs[hid];q=d.get('task')
                assert set(x[0]for x in u['decoded'])==set(x[0]for x in d['active'])
                for i,tok in u['decoded']:
                    history[i].append(tok);stamps[i].append(end)
                if q:
                    j=h.run;i=j.sid;n=q['end']-q['start']
                    assert j.p0+j.done==q['start']
                    if q['mix']:
                        assert j.seq in sim.booked and n<=124
                        sim.sampled_jobs[hid]=(j.seq,j.done,sim.now)
                    if u['first']is not None:
                        assert q['kind']!='sb' and q['last']
                        history[i].append(u['first']);stamps[i].append(end)
                    sim.on_chunk(hid,(j,n))
                    if q['kind']=='sb':
                        assert sim.S[i].sb_len==q['end'],(q,sim.S[i].sb_len)
                    if fault is not None and i in lost:
                        lost[i].setdefault('route',[hid,q['kind'],q['actual'],start-fault])
                    sends.append([hid,i,j.kind,len(q.pop('ids'))])
                rows.append([hid,d['layout'],[x[0]for x in d['active']],q,{k:v for k,v in u.items()if k not in ['decoded','first']}])
            track.append([start,end,rows])
        verify(sim)
        for i,x in lost.items():
            stack=stamps[i][x['n']:]
            x['pause']=x['ttft']+stack[0]-fault if stack else None
            x['post']=len(stack)
            x['end_state']=sim.S[i].state
        correct=dev.validate(lost,history)
        data=dict(job=job,device=dev.real,source=sim.source,initial=loc,setup=elapsed,
            setup_times={i:[r['initial'],r['total']]for i,r in init.items()},origin=t0,events=sim.record,cut=fault,kill=kill,
            exposed=exits,loss=lost,rounds=track,ticks=ticks,stamps=stamps,transfers=sends,
            pledge=sim.gpu_us,bytes=sim.seal['id_wire']+sim.seal['recovery_wire'],shutdown=dump(sim),correct=correct)
        assert not job['arm'].endswith('-off')or not any(x[1]=='offer'and x[5]for x in sim.record)
        return data
def save(root,i,v):
    import gzip
    p=root/f'{i:02d}.gz'
    with p.open('xb')as f:
        f.write(gzip.compress(json.dumps(v,separators=(',',':')).encode(),mtime=0))
    print(i,v['job'],len(v['loss']),v['pledge'],[(x['ack'],x['post'],x.get('route'))for x in v['loss'].values()],flush=True)
if __name__=='__main__':
    root=Q/sys.argv[1];root.mkdir(exist_ok=True)
    for i,j in enumerate(schedule()):save(root,i,run(j,Clock()))
