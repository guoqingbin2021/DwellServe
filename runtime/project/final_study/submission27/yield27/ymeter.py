"""Read-only counters. No changes to assignments, event clocks or billing."""
from sweep import *
from sweep import build as reference,DEPS as OLD
DEPS=['../comatch27/'+k for k in OLD+['sweep.py']]
def meter(base):
    class Meter(base):
        def attach_group(self):
            super().attach_group()
            self.accounting=Counter();self.chains={};self.journal=[]
        def commit(self,s,h,p):
            start=s.sb_len;g=self.gpu_us;virgin=s.sb is None
            ok=super().commit(s,h,p)
            if ok:
                if virgin or s.id not in self.chains:
                    self.chains[s.id]=len(self.journal)
                    self.journal.append([0,0,0,0,0,0,0,0])
                t=self.journal[self.chains[s.id]]
                t[0]+=self.gpu_us-g;t[1]+=p-start;t[2]+=1;t[7]+=int(self.scoring())*(self.gpu_us-g)
            return ok
        def on_tick(self,i,ep):
            c=self.accounting
            if self.scoring():
                for s in self.active.values():
                    if s.state!='gen' or s.host not in self.live:continue
                    if s.id not in self.steps or s.id not in self.since or s.hit:
                        c['unknown']+=1;continue
                    c['seen']+=1
                    n=max(0,int((self.now-s.gen_start)/self.steps[s.id]))
                    end=s.ctx+n
                    slack=self.admission_slack(s)-max(self.delays)
                    if slack<=0:c['late']+=1;continue
                    k=math.floor(slack/.02)
                    if limit(0,s.ctx,k)>=end:c['cold']+=1;continue
                    if limit(s.ctx,s.ctx,k)<end:c['beyond']+=1
                    if s.sb is None:
                        c['missing']+=1
                        c['missing_pos_'+str(s.ctx//2000)]+=1
                        c['missing_age_'+str(n//500)]+=1
                        continue
                    t=self.journal[self.chains[s.id]]
                    t[3]+=1
                    if not s.sb_len or limit(s.sb_len,s.ctx,k)<end:
                        t[4]+=1;c['thin']+=1;continue
                    h=self.H[s.sb]
                    if not physical(h,s.id,self.since[s.id]+TURN+EXTRA):
                        t[5]+=1;c['jam']+=1;continue
                    if self.queue(h)>0 and limit(s.sb_len,s.ctx,math.floor((slack-self.queue(h))/.02))<end:
                        c['queue_wait']+=1;continue
                    t[6]+=1;c['useful']+=1
            return super().on_tick(i,ep)
        def summary(self,*args):
            c=self.accounting
            assert c['seen']==sum(c[k]for k in ['cold','late','missing','thin','jam','queue_wait','useful'])
            assert self.gpu_us==sum(t[0]for t in self.journal)
            self.seal.update({'meter_'+k:v for k,v in c.items()})
            z=super().summary(*args);z['journal']=self.journal
            return z
    return Meter
def build(j,a,pred):
    return meter(reference(j,a,pred) if a in ('shadow','load','risk') else make_live(j,{'old':'hazard','intact':'whole'}[a],pred))
