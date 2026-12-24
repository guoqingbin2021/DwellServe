"""Common controller for leave-time, context horizon, receiver information switches."""
from ledger_probe import P,C,v,mod,base,small,read,simulate,setup,stage,Counter,math,sys,traceback
from exclusive import controller
from elastic import FULL,TURN,EXTRA,fits
from itertools import product
import json
def trials(j,name):
    use_s,use_h,use_r=map(int,name[:3]);extra=name[3:]
    class Common(controller(j,'one',Counter())):
        def permit_context(self,s,source,end):
            if extra=='any':return True
            if s.sb is not None and not use_s:return True
            if use_s:
                horizon=self.until_reset(s,end)if use_h else self.now+300.
                return source.dep<=horizon
            r=self.p(source)
            peers=[self.p(h)for h in self.live.values() if h.present and not h.leaving and h.prim]
            if not peers:return False
            if extra=='rank':return r>0 and r>=max(peers)
            # Convert risk over the actual estimated remaining context to a 5min equivalent.
            if use_h:
                window=max(0,self.until_reset(s,end)-self.now)
                r=1-(1-r)**(window/300.)
            return r>0 and len(peers)*r>=sum(peers)
        def prepare(self,s,source,end):
            if s.sb_busy or s.rec is not None or s.ready is not None or s.xfer is not None:return
            if source.leaving or source.gone or s.host!=source.id or end<=s.sb_len or end<=0:return
            if extra=='late'and s.state=='queued':return
            if not self.permit_context(s,source,end):return
            # R reveals whether a receiver outlives the owner and its departure ordering.
            if s.sb is not None and (s.sb not in self.live or (use_r and self.H[s.sb].dep<=source.dep)):self.drop_sb(s)
            mem,work,credit=self.inputs()
            new=s.sb is None
            amt=end-s.sb_len+512*int(new)
            if (new and not credit)or amt>mem or work<=0:return
            saved=s.ctx;self.doing=True
            try:
                s.ctx=end
                if self.price(s,end)>work:return
                choices=[]
                for h in self.live.values() if new else (self.H[s.sb],):
                    if h.id==source.id or not h.present or h.leaving or h.gone or s.id in h.prim:continue
                    if use_r and h.dep<=source.dep:continue
                    if self.free(h,False)<amt or len(h.prim)>2:continue
                    target=min(FULL,end+TURN+EXTRA) if s.state!='think'else FULL
                    shared=any(self.S[i].host==source.id for i in h.sb)
                    rank=-h.dep if use_r else self.p(h)
                    choices.append(((not fits(h,s.id,target),shared,h.ngen,self.queue(h),-self.free(h,False),rank,h.id),h))
                if not choices:return
                h=min(choices,key=lambda x:x[0])[1]
                if self.commit(s,h,end):self.extra_issued+=1
            finally:
                self.doing=False;s.ctx=saved
        def optimise(self):
            if extra=='early':return
            def order(s):
                h=self.H[s.host];return (h.dep if use_s else -self.p(h),s.ctx,s.id)
            for s in sorted((s for s in self.active.values()if self.available(s)),key=order):
                if self.available(s):self.prepare(s,self.H[s.host],s.ctx)
    return Common
def one(x):
    j,folder,tag,arms=x
    f=P/folder/(str(j['seed'])+'.gz')
    if f.exists():assert read(f)['tag']==tag;return
    b,h=stage(j,'dev',4);ref=None;rows={}
    old=read(C/'extended'/f.name)['rows']
    for name in arms:
        out={}
        def make():return setup(trials(j,name),out)
        try:
            y,z=simulate(j,b,h,'base',name,ref,make)
            if ref is None:ref=z
            if name=='111':
                assert y['detail']==old['one']['detail']
                for k,u in y['row'].items():
                    if k!='arm':assert u==old['one']['row'][k],k
            y['audit']=out;rows[name]=y
        except Exception:
            print("FAIL",name,j,traceback.format_exc(),flush=True);raise
    rows['online']=old['online']
    for label,m in [('joint','both'),('depth','two')]:rows[label]=read(C/'restricted'/f.name)['rows']['base'][m]
    v.emit(f,dict(tag=tag,rows=rows))
def run(folder,n):
    js=small(base.tasks('panel'))
    arms=['111','110','101','100','011','010','001','000','000rank','000any','111late','111early']
    if folder!='matrix':js=js[::12]
    q=P/folder;q.mkdir(exist_ok=True);l=q/'lock.json'
    v.stable(l,dict(jobs=js,arms=arms,prior=v.digest(C/'extended/lock.json'),sources={k:v.digest(P/k)for k in ('ledger_probe.py','plan.json','matrix.py')}))
    js.sort(key=lambda j:-read(C/'extended'/f"{j['seed']}.gz")['rows']['online']['row']['turns'])
    v.pool(one,[(j,folder,v.digest(l),arms)for j in js],n)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
