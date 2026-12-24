"""Replay adapter. Keep the old event loop, service contracts and measured duration tables."""
from opportunity import *
from windows_policy import select
class Pause:
    policy='min'
    def attach_group(self):
        super().attach_group()
        self.stopped_decodes={}
        self.issued={}
        self.audit=[]
        self.pause_stats=Counter()
        self.completed=set()
    def account(self,t):
        # Move the local decode clock only for the time that has actually elapsed.
        if self.stopped_decodes:
            for sid,(start,until,ep,k,info) in list(self.stopped_decodes.items()):
                s=self.S[sid]
                if s.state!='gen' or s.epoch!=ep or s.k!=k:
                    del self.stopped_decodes[sid]
                    continue
                dt=max(0.,min(t,until)-max(self.now,start))
                if dt:
                    s.gen_start+=dt;s.gen_end+=dt
                    row=self.calls[self.index[sid,k]]
                    row[4]+=dt
                    assert row[2]+row[4]<=self.W['slo']+1.e-7
                    info['pause']+=dt
                    assert info['pause']<=info['debit']+1.e-7
                    log=self.books.get(sid)
                    if log:log.stamp=(ep,k,s.gen_start)
                    self.pause_stats['seconds']+=dt
                if t>=until-1.e-11:del self.stopped_decodes[sid]
        return super().account(t)
    def on_gend(self,sid,ep):
        s=self.S[sid]
        if s.epoch==ep and s.state=='gen' and self.now<s.gen_end-1.e-8:
            self.push(s.gen_end,'gend',sid,ep)
            return
        return super().on_gend(sid,ep)
    def on_stream_send(self,sid,log):
        if self.valid(sid,log):
            n=log.length+self.segments[sid]+1
            if log.count(self.now)<n:
                self.push(log.stamp[-1]+n*log.step+1.e-8,'stream_send',sid,log)
                return
        return super().on_stream_send(sid,log)
    def on_hdep(self,hid,arg):
        for sid in list(self.H[hid].prim):
            if sid in self.stopped_decodes:
                self.stopped_decodes.pop(sid)
                self.pause_stats['lost_during']+=1
        return super().on_hdep(hid,arg)
    def kick(self,h):
        z=head(self,h) if self.policy!='share' else None
        if z is None:return super().kick(h)
        j,t,s=z
        key=(t.id,t.k,t.epoch)
        if j.done==0 and key not in self.completed:
            self.completed.add(key)
            c=costs(self,j)
            slack=self.W['slo']-(self.now-t.call_t)
            limit=self.admission_slack(s)
            step=self.steps[s.id]
            opt=select(c,slack,limit,step,self.policy)
            if opt is not None:
                info=dict(**opt,call=key,other=(s.id,s.k,s.epoch),start_time=self.now,limit=limit,slack=slack,step=step,pause=0.,slices=0,wait=0.)
                self.audit.append(info);self.issued[key]=info
        ticket=self.issued.get(key)
        if ticket is None or (s.id,s.k,s.epoch)!=ticket['other']:return super().kick(h)
        block=j.done//1024
        if block<ticket['start'] or block>=ticket['end']:return super().kick(h)
        if ticket['slices'] and abs(self.now-ticket['until'])>1.e-7:return super().kick(h)
        step=self.steps[s.id]
        wait=0. if ticket['slices'] else (-(self.now-s.gen_start))%step
        if wait>step-1.e-8:wait=0.
        n=min(j.n-j.done,1024)
        due=self.g.t_pre(n,j.p0+j.done)
        if due>self.admission_slack(s)+1.e-8:return super().kick(h)
        old=self.g.t_pre
        def gated(size,pos):
            assert size==n and pos==j.p0+j.done
            return (wait+due)/(1+self.W['beta_pre'])
        self.g.t_pre=gated
        try:ans=super().kick(h)
        finally:self.g.t_pre=old
        assert h.run is j and abs(h.busy_until-self.now-due-wait)<1.e-7
        ticket['wait']+=wait;ticket['slices']+=1;ticket['until']=h.busy_until
        assert s.id not in self.stopped_decodes
        self.stopped_decodes[s.id]=(self.now+wait,h.busy_until,s.epoch,s.k,ticket)
        return ans
    def summary(self,*a):
        assert not self.stopped_decodes
        v=super().summary(*a)
        sets={k:set()for k in ('U','D','E','A')}
        for (sid,k),idx in self.index.items():
            t,_,p,aff,stall,_=self.calls[idx]
            if not self.W['m0']<=t<self.W['m1']:continue
            if aff:sets['E'].add(sid)
            if p+stall>self.W['slo']:
                sets['D' if aff else 'U'].add(sid);sets['A'].add(sid)
        assert len(sets['A'])==v['A'] and len(sets['D'])==v['D']
        v.update(sets={k:sorted(a)for k,a in sets.items()},U=len(sets['U']),F=len(sets['D']-sets['U']),E=len(sets['E']),
            pauses=self.audit,seconds=self.pause_stats['seconds'],lost_during=self.pause_stats['lost_during'])
        return v
def model(rule):
    class Controller(Pause,panel.algo.controller('risk_both')):
        policy=rule
    return Controller
def trial(j):
    z=lab.compare(j,model('min'))
    return dict(seed=j['seed'],A=z['A'],D=z['D'],pause=z['seconds'],plans=len(z['pauses']))
if __name__=='__main__':
    with ProcessPoolExecutor(6)as e:print(list(e.map(trial,lab.tasks())))

