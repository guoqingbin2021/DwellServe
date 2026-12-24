"""Separate background admissions from offline offers. Same physical engine, billing and events."""
from churn import P,O,plan,base,mod,v,thin,prep,simulate,small,read,sys,math,traceback,Counter
from elastic import FULL,TURN,EXTRA,fits
from profile_cost import mixed
import inspect
def controller(j,mode,count):
    original={'legacy':'epoch','one':'epoch','two':'depth','both':'joint','thin':'jointdepth','balanced':'epoch','sustain':'epoch','tight':'jointdepth','stable':'jointdepth'}[mode]
    class Restricted(mod.make(j,'prior',original)):
        doing=False
        def attach_group(self):
            super().attach_group()
            if mode in ('sustain','tight','stable'):
                self.horizon=True;self.gated=False
        def prepare(self,s,source,end):
            self.doing=True
            try:return super().prepare(s,source,end)
            finally:self.doing=False
        def price(self,s,end):
            if mode!='legacy' and not self.doing:return math.inf
            return super().price(s,end)
        def commit(self,s,h,end):
            if not self.doing and mode!='legacy':raise AssertionError('outside offline set')
            old=self.gpu_us;ok=super().commit(s,h,end)
            if ok:
                name='planned'if self.doing else 'other'
                count[name]+=1;count[name+'_us']+=self.gpu_us-old
                if not self.doing:
                    caller=sys._getframe(1).f_code
                    count['outside_'+caller.co_filename.replace('\\','/').split('/')[-1]]+=1
            return ok
        def select_size(self,s):
            n=super().select_size(s)
            if mode in ('sustain','tight','stable')and s.sb is not None:return n or 4
            return n
        def choose_live(self,s,exclude,stay):
            if mode not in ('balanced','stable'):return super().choose_live(s,exclude,stay)
            x=s.calls[s.k][0];target=x+TURN+EXTRA
            dt=self.W['slo']-(self.now-s.t0 if stay is None else 0.)
            options=[];life=0;pos=0
            for k,(a,o,gap,reset,*_)in enumerate(s.calls[s.k:]):
                if k and reset:break
                life+=(gap if k else 0.)+self.g.t_replay(a,pos)+self.g.t_dec(2,pos+a)*o
                pos+=a+o
            for h in self.live.values():
                here=h.id==stay
                if not h.present or h.leaving or h.id in exclude or s.id in h.sb:continue
                n=len(h.prim)-int(here)
                if not here and (n>=2 or any(i in self.growth for i in h.prim)):continue
                if not fits(h,s.id,target):continue
                lag=self.queue(h)+(mixed(x) if h.ngen else self.g.t_replay(x))
                if s.id==self.overtaking and lag>dt:continue
                safe=h.dep>self.now+life+lag
                key=(not safe,n,bool(h.sb),h.dep if safe else -h.dep) if mode=='balanced' else (not safe,bool(h.sb),n,-h.dep)
                options.append(((lag>dt,*key,lag,not here,h.id),h))
            return min(options,key=lambda x:x[0])[1] if options else None
    return Restricted
def one(arg):
    j,folder,tag,k,cells=arg
    f=P/folder/(str(j['seed'])+'.gz')
    if f.exists():assert v.getfile(f)['tag']==tag;return
    b,h=prep(j,k);rows={};ref=None
    for grid,modes in cells.items():
        rows[grid]={}
        for mode in modes:
            count=Counter()
            try:
                x,z=simulate(j,b,h,grid,mode,ref,lambda:controller(j,mode,count))
                if ref is None:ref=z
                x['counters']=dict(count)
                assert count['planned']==x['row']['preps']
                if mode!='legacy':assert not count['other']
                rows[grid][mode]=x
            except Exception:
                print("FAIL",j,grid,mode,traceback.format_exc(),flush=True);raise
    v.emit(f,dict(tag=tag,rows=rows))
def run(folder,n):
    js=small(base.tasks('panel'));k=read(P/'choice.json')['run']
    catalogs={'main':['legacy','one','two','both','thin','balanced','sustain','tight','stable'],'other':['one','thin','stable']}
    cells={g:catalogs['main' if g in ['base','high']else 'other']for g in plan['grid']}
    if folder.startswith('pilot'):js=js[::12];cells={'base':catalogs['main']}
    if folder.startswith('test'):js=js[12:13];cells={'base':catalogs['main']}
    q=P/folder;q.mkdir(exist_ok=True);lock=q/'lock.json'
    v.stable(lock,dict(jobs=js,k=k,cells=cells,sources={f:v.digest(P/f) for f in ['protocol.json','steady.py','churn.py','exclusive.py','choice.json','capacity_choice.py']},prior=v.digest(P/'sweep/lock.json')))
    args=[(j,folder,v.digest(lock),k,cells) for j in js]
    if n==1:
        for a in args:one(a)
    else:v.pool(one,args,n)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
