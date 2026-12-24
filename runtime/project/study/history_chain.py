"""Charge earlier generated spans as serial positions. Preserve input-chunk boundaries across turns."""
from qualification import *
from profile_cost import factor
from collections import defaultdict
class Chain(Checked):
    close_mode='off'
    def attach_group(self):
        super().attach_group()
        self.spans=defaultdict(list);self.since={}
        self.hist_paid=0.;self.roll_paid=0.
    def issue_call(self,s):
        # Only when a committed call actually discards its prior history.
        if s.calls[s.k][3]and s.rec is None and s.ready is None and s.xfer is None:
            self.spans[s.id].clear()
        return super().issue_call(s)
    def start_gen(self,s):
        self.since[s.id]=s.ctx
        return super().start_gen(s)
    def on_gend(self,sid,ep):
        s=self.S[sid]
        if ep!=s.epoch or s.state!='gen':return super().on_gend(sid,ep)
        start=self.since.pop(sid);end=s.ctx+s.gen_o
        spans=self.spans[sid]
        assert (not spans or spans[-1][1]<=start) and start<=end<=12000,(sid,spans,start,end)
        if start<end:spans.append((start,end))
        super().on_gend(sid,ep)
        if self.close_mode=='off' or s.state!='think' or s.sb is None or self.admit_q or not self.available(s):return
        n=end-s.sb_len
        if n<=0 or n>8 or s.sb_len<start:return
        if self.close_mode=='retire'and s.ctx>=9000:return
        h=self.H[s.sb]
        if h.leaving or not h.present or self.free(h,False)<n:return
        mem,work,_=self.inputs()
        if n>mem or self.price(s,end)>work or s.sb is None:return
        assert self.commit(s,h,end)
        if self.scoring():self.c['closing']+=1;self.c['closing_steps']+=n
    def edges(self,s,lo,hi):
        assert 0<=lo<=hi
        pos=lo
        for a,b in self.spans[s.id]:
            if pos>=hi:break
            if pos>=b:continue
            while pos<min(a,hi):
                n=min(1024,min(a,hi)-pos)
                yield pos,n,False
                pos+=n
            if pos>=hi:break
            if pos<b:
                n=min(hi,b)-pos
                yield pos,n,True
                pos+=n
        while pos<hi:
            n=min(hi-pos,1024)
            yield pos,n,False
            pos+=n
        assert pos==hi
    def depth(self,s,h):
        raw=super().depth(s,h)
        if raw<=s.sb_len or raw==s.ctx:return raw
        for p,n,is_output in self.edges(s,s.sb_len,s.ctx):
            if p+n>=raw:return raw if is_output else p+n
        raise ValueError('unreachable depth')
    def bill_older(self,s,p):
        raw=sum(n*self.rate if serial else self.g.t_pre(n,t) for t,n,serial in self.edges(s,s.sb_len,p))
        return raw*(1+self.W['beta_pre'])
    def price(self,s,p):
        return max(super().price(s,p),self.bill_older(s,p))
    def commit(self,s,h,p):
        # The legacy engine debits the old contiguous-block charge; prepay only the difference.
        b=int((self.now-self.W['t_start'])//30)
        base_fee=sum(self.g.t_pre(min(1024,p-t),t)for t in range(s.sb_len,p,1024))*(1+self.W['beta_pre'])
        fee=self.price(s,p);assert fee>=base_fee-1e-10
        before=self.budget_use.get(b,0.)
        if fee+before>30*self.W['work_frac']*len(self.live)+1e-9:return False
        self.budget_use[b]=before+max(0.,fee-base_fee)
        ok=super().commit(s,h,p)
        if not ok:self.budget_use[b]=before
        else:
            assert abs(self.budget_use[b]-before-fee)<=1e-7
            if self.scoring():self.hist_paid+=fee-base_fee
        return ok
    def kick(self,h):
        if h.run or not h.q or h.gone:return super().kick(h)
        # Mirror the common EDF demotion of already late interrupted jobs.
        def priority(j):
            dl=j.dl
            if j.kind in ('rec','delta') and j.sid in self.frozen:
                s=self.S[j.sid]
                if s.state=='intr'and s.stall_t+self.admission_slack(s)<self.now:dl=self.now+2*self.W['slo']
            return j.kind=='sb',dl,j.seq
        j=min(h.q,key=priority)
        if j.kind not in ('sb','rec','delta'):return super().kick(h)
        s=self.S[j.sid];lo=j.p0+j.done;hi=j.p0+j.n
        if j.kind!='sb'and s.state=='intr'and j.sid in self.frozen:hi=min(hi,self.frozen[j.sid][0])
        if hi<=lo:return super().kick(h)
        at,n,output=next(self.edges(s,lo,hi));assert at==lo
        if output:n=min(4,n) # preempt every four paid serial forward passes
        old=self.g.t_pre;block=self.g.chunk;reserve=self.W['sb_chunk']
        self.g.chunk=self.W['sb_chunk']=n
        def exact(num,pos):
            assert num==n and pos==lo,(num,n,pos,lo,j.kind)
            elapsed=self.rate*n if output else old(n,lo)
            # Measured.kick uses a uniform block estimate. Apply the correct factor once.
            if h.ngen:elapsed*=factor(1 if output else n,lo)/(1+self.W['beta_pre'])
            return elapsed
        self.g.t_pre=exact
        try:r=super().kick(h)
        finally:self.g.t_pre=old;self.g.chunk=block;self.W['sb_chunk']=reserve
        if h.run is j and self.scoring() and output:
            self.c['older_'+j.kind]+=n
        return r
    def summary(self,*args):
        assert not self.since
        r=super().summary(*args)
        r.update(serial_reserve_h=self.hist_paid/3600,closing=self.c['closing'],
            historical_sb=self.c['older_sb'],historical_rec=self.c['older_rec']+self.c['older_delta'])
        return r
def experiment(j,pack,a,measured=True,cls=Chain,truncate=None,perturb=False):
    act,arm=a.split('~')
    class Model(cls):
        close_mode=act
        greedy_test=arm=='same_greedy'
    r=evaluate_renew(j,pack,ARMS_Q[arm],measured,Model,truncate,perturb)
    if truncate is None:r['arm']=a
    return r
protect_run.simulate=experiment
chainfiles=d4+['qualification.py','history_chain.py']
if __name__=='__main__':
    study('chain_fit',sample(),['off~candidate','off~full','off~short','off~early_full','retire~candidate','retire~early_full','retire~same_greedy'],
        'Development. Charge every previous generated position serially, including when the missing prefix belongs to a previous call. Keep original input chunks. Group up to 4 paid sequential steps between preemptions. Close small confirmed tails during tool waits or leave for the next turn. This is a timing model, not a proof of cross-host determinism.',chainfiles)
