"""No lookahead in placement or eviction. Privileged eligibility is inherited only by the notice experiment."""
from driver import *
from profile_cost import mixed
def couple(parent,kind):
    # Two maximum-size reservations fit. A third is legal only if the original fits() proof holds.
    assert 2*FULL<=26000
    class Receiver(parent):
        def choose_live(self,s,exclude,stay):
            if kind in ('none','dest'):return super().choose_live(s,exclude,stay)
            x=s.calls[s.k][0];target=x+TURN+EXTRA
            dt=self.W['slo']-(self.now-s.t0 if stay is None else 0.)
            options=[]
            for h in self.live.values():
                here=h.id==stay
                if not h.present or h.leaving or h.id in exclude or s.id in h.sb:continue
                n=len(h.prim)-int(here)
                if not here and (n>=2 or any(i in self.growth for i in h.prim)):continue
                if not fits(h,s.id,target):continue
                lag=self.queue(h)+(mixed(x) if h.ngen else self.g.t_replay(x))
                if s.id==self.overtaking and lag>dt:continue
                crossing=bool(h.sb and n>=1)
                if kind=='pledge'and crossing and not here:continue
                if kind=='single'and crossing and not here:
                    if any(self.S[i].state=='gen' and self.S[i].sb_len==self.S[i].ctx for i in h.sb):continue
                # Prefer not to turn a one-primary receiver into a two-primary receiver.
                damage=max(0,sum(h.prim.values())-h.prim.get(s.id,0)+target+sum(h.sb.values())-26000)
                if kind=='pool':
                    # Pack safe active primaries before consuming the final flexible slot.
                    spread=(crossing,damage,-n)
                else:spread=(crossing,damage,n)
                options.append(((lag>dt,*spread,self.p(h),lag,not here,h.id),h))
            return min(options,key=lambda a:a[0])[1] if options else None
        def priority(self,s,h,hp,end,amt):
            target=min(FULL,end+TURN+EXTRA)
            shared=any(self.S[i].host==hp.id for i in h.sb)
            if kind=='none':
                return not fits(h,s.id,target),shared,h.ngen,self.queue(h),-self.free(h,False),self.p(h),h.id
            # Guarantee enough growth space for the two complete contexts when possible.
            others=sum(n for i,n in h.sb.items()if i!=s.id)
            gap=max(0,len(h.prim)*FULL+target+others-26000)
            return (not fits(h,s.id,target),bool(gap),shared,bool(others),gap,len(h.prim),h.ngen,self.queue(h),self.p(h),-self.free(h,False),h.id)
        def prepare(self,s,source,end):
            if s.sb_busy or s.rec is not None or s.ready is not None or s.xfer is not None:return
            if source.leaving or source.gone or s.host!=source.id or end<=s.sb_len or end<=0:return
            if not self.permit_context(s,source,end):return
            if s.sb is not None and s.sb not in self.live:self.drop_sb(s)
            mem,work,credit=self.inputs()
            new=s.sb is None;amt=end-s.sb_len+512*int(new)
            if (new and not credit)or amt>mem or work<=0:return
            saved=s.ctx;self.doing=True
            try:
                s.ctx=end
                if self.price(s,end)>work:return
                choices=[]
                for h in self.live.values()if new else(self.H[s.sb],):
                    if h.id==source.id or not h.present or h.leaving or h.gone or s.id in h.prim:continue
                    if self.free(h,False)<amt or len(h.prim)>2:continue
                    choices.append((self.priority(s,h,source,end,amt),h))
                if not choices:return
                h=min(choices,key=lambda a:a[0])[1]
                if self.commit(s,h,end):self.extra_issued+=1
            finally:self.doing=False;s.ctx=saved
    return Receiver
def run(arg):
    j,k,arms,tag=arg;name=f"{j['seed']}-{k}.gz";f=P/'release'/name
    if f.exists():assert read(f)['tag']==tag;return
    b,h=stage(j,'dev',k)
    def make(a):return couple(variant(j,'10early'),a)
    rows=execute(j,k,b,h,arms,make)
    z=read(P/'origin'/name)['rows']['10early']
    assert rows['none']['detail']==z['detail']
    for key,x in z['row'].items():
        if key!='arm':assert rows['none']['row'][key]==x,key
    v.emit(f,dict(tag=tag,rows=rows))
if __name__=='__main__':launch('release',['none','dest','soft','single','pledge','pool'],run,int(sys.argv[1]),['receiver.py','origin/lock.json'])
