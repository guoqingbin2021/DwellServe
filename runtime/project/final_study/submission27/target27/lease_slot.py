"""Time-limited, revocable receiver preference. Never stop resident growth or delay an otherwise admissible request."""
from aim import *
from profile_cost import mixed
def allot(j,p,mode):
    short=mode.startswith('bit')
    if short:parent=couple(variant(j,'10early'),'soft')
    else:parent=policy(j,p,'score','soft')
    class Lease(parent):
        def attach_group(self):
            super().attach_group()
            self.history_late=set()
        def is_late(self,s):
            if s.id in self.history_late:return True
            for k in range(max(0,s.k-1),s.k):
                c=self.calls[self.index[s.id,k]]
                if c[2]+c[4]>1:
                    self.history_late.add(s.id)
                    return True
            return False
        def permit_context(self,s,source,end):
            if not super().permit_context(s,source,end):return False
            if s.sb is not None or short:return True
            r=self.p(source)
            if mode in ('select','selectfit','masked'):
                # Burst threshold rises with the debit of the scarcer of the two resources.
                pressure=max(self.gpu_us/3068456,self.wire/96561068)/max(1,self.credit_n)
                threshold=.012+.035*max(0,pressure-.55)/.45
                if r<threshold:return False
            if mode in ('intact','selectfit') and self.is_late(s) and r<.045:return False
            return True
        def claim_value(self,h):
            if not h.sb:return 0.
            value=0.
            for sid in h.sb:
                s=self.S[sid]
                if s.host not in self.live:continue
                hp=self.H[s.host]
                waiting=s.state=='queued'
                if s.state=='gen':
                    if not self.feasible(s):continue
                    l=self.books.get(sid)
                    if l is None:continue
                    if (l.count(self.now)-l.length)*self.rate>1.:continue
                elif not waiting:continue
                value=max(value,self.p(hp)*(1.-self.p(h))*(.5 if waiting else 1.))
            return value
        def choose_live(self,s,exclude,stay):
            x=s.calls[s.k][0];target=x+TURN+EXTRA
            dt=1.-(self.now-s.t0 if stay is None else 0.)
            options=[]
            for h in self.live.values():
                here=h.id==stay
                if h.id in exclude or not h.present or h.leaving or s.id in h.sb:continue
                n=len(h.prim)-int(here)
                if not here and (n>=2 or any(i in self.growth for i in h.prim)):continue
                if not fits(h,s.id,target):continue
                lag=self.queue(h)+(mixed(x)if h.ngen else self.g.t_replay(x))
                if s.id==self.overtaking and lag>dt:continue
                crossing=n>=1 and h.sb
                claim=self.claim_value(h)if crossing else 0.
                # Going past the SLO cutoff has lexicographic priority over backup preference.
                # All originally feasible primary choices stay available.
                risk=self.p(h)
                if mode in ('trade','bit_trade'):
                    key=(n,risk+claim,lag)
                elif mode in ('front','intact','selectfit','bit_front'):
                    key=(n,claim>=.03,risk+claim,lag)
                elif mode in ('busy','bit_busy'):
                    key=(claim>=.03,n,risk+claim,lag)
                else:
                    key=(claim>0,n,risk+claim,lag)
                options.append(((lag>dt,*key,not here,h.id),h))
            return min(options,key=lambda a:a[0])[1]if options else None
        def priority(self,s,h,hp,end,amt):
            target=min(FULL,end+TURN+EXTRA)
            remaining=sum(h.prim.values())+sum(n for i,n in h.sb.items()if i!=s.id)
            # Prefer the receiver retaining a full growth quantum after admission.
            head=26000-remaining-target
            same=any(self.S[i].host==hp.id for i in h.sb)
            return (not fits(h,s.id,target),head<0,same,len(h.prim)>=2,h.ngen,self.queue(h),self.p(h),-head,h.id)
    return Lease
arms=['trade','busy','front','intact','select','selectfit','free','bit_front','bit_busy']
def run(arg):
    j,k,arms,tag=arg;name=f"{j['seed']}-{k}.gz";f=P/'slot'/name
    if f.exists():assert read(f)['tag']==tag;return
    b,h=stage(j,'dev',k);p=scores(j)
    assert set(p)==set(h)
    rows=execute(j,k,b,h,arms[1:],lambda a:allot(j,p,a))
    rows['online']=read(P/'origin'/name)['rows']['online']
    v.emit(f,dict(tag=tag,rows=rows))
prereq=['lease_slot.py','aim.py','receiver.py','landmarks.py','scores/lock.json','origin/lock.json']
if __name__=='__main__':launch('slot',['online']+arms,run,int(sys.argv[1]),prereq)
