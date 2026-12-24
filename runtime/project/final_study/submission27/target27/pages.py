"""Lend unused decode headroom only after the full primary claim has passed admission.
Logical promises remain unavailable to all other primaries. Borrowing has strict priority below them.
"""
from confirm import *
from elastic import safe
def lend(parent,unit,strict):
    class Pages(parent):
        def attach_group(self):
            self.promises={};self.ticket=0;self.page_stats=Counter()
            super().attach_group()
        def promised(self,h,i):
            r=self.promises.get(i)
            return r[1]if r and r[0]==h.id else h.prim[i]
        def hard(self,h):
            seq=[self.promised(h,i)for i in h.prim]
            assert safe(seq) and sum(seq)<=self.g.cap,(h.id,h.prim,seq)
            return sum(seq)
        def free(self,h,evict_ok):
            n=super().free(h,evict_ok)
            if evict_ok and self.promises:
                n=min(n,self.g.cap-sum(self.promised(h,i)for i in h.prim))
            return n
        def reclaim(self,h,i,amount):
            cap=self.promised(h,i);now=h.prim[i]
            assert now<=amount<=cap
            diff=amount-now
            if diff:
                label=self.bump if hasattr(self,'bump')else ''
                self.bump='reclaim'
                try:self.evict_sb(h,diff)
                finally:self.bump=label
                h.prim[i]+=diff;self.primary_tokens+=diff;self.check(h);self.page_stats['reclaims']+=1
            if amount==cap:self.promises.pop(i,None)
        def clear(self,h):
            for i in list(h.prim):
                if i in self.promises:self.reclaim(h,i,self.promised(h,i))
        def settle(self):
            # Do not offer a promotion based on capacity that was only lent temporarily.
            for s,_ in self.pending:
                if s.sb is not None and s.sb in self.live:
                    self.clear(self.H[s.sb])
        def on_window_close(self,a,b):
            self.settle();return super().on_window_close(a,b)
        def flush(self):
            self.settle();return super().flush()
        def reserve(self,h,s,tok):
            if s.id not in h.prim and len(h.prim)>=2:self.clear(h)
            if s.id in self.promises and self.promises[s.id][0]==h.id:
                assert s.state!='gen'
                self.promises.pop(s.id)
            super().reserve(h,s,tok)
            self.hard(h)
        def release_primary(self,h,i):
            if i in self.promises and self.promises[i][0]==h.id:self.promises.pop(i)
            return super().release_primary(h,i)
        def start_gen(self,s):
            super().start_gen(s)
            h=self.H[s.host]
            if unit>=TURN or len(h.prim)>2 or s.id not in self.steps or s.state!='gen':return
            if strict and not h.sb:return
            first=s.ctx+EXTRA+unit;full=h.prim[s.id]
            assert first<full and full>=s.ctx+EXTRA+TURN
            assert s.id not in self.promises
            self.ticket+=1
            step=self.steps[s.id]
            assert step>0
            self.promises[s.id]=(h.id,full,self.ticket,step)
            h.prim[s.id]=first;self.primary_tokens-=full-first
            self.page_stats['lent']+=1;self.page_stats['positions']+=full-first
            self.hard(h);self.check(h)
            self.push(self.now+(unit-1)*step,'ds_grow',s.id,self.ticket)
        def on_ds_grow(self,i,ticket):
            info=self.promises.get(i)
            if info is None or info[2]!=ticket:return
            hid,cap,_,step=info;h=self.H[hid];s=self.S[i]
            assert s.host==hid and s.state=='gen'
            n=h.prim[i]-s.ctx-EXTRA
            assert int((self.now-s.gen_start+1.e-8)/step)<=n
            target=min(TURN,n+unit)
            self.reclaim(h,i,s.ctx+EXTRA+target)
            if target==TURN and i in self.promises:self.reclaim(h,i,cap)
            if i in self.promises:self.push(self.now+(target-n)*step,'ds_grow',i,ticket)
        def on_gend(self,i,ep):
            s=self.S[i]
            if i in self.promises and s.epoch==ep and s.state=='gen' and self.now>=s.gen_end-1.e-8:
                assert self.H[s.host].prim[i]>=s.ctx+EXTRA+s.gen_o
                self.promises.pop(i)
            return super().on_gend(i,ep)
        def on_hdep(self,hid,arg):
            h=self.H[hid]
            for i in list(h.prim):
                if i in self.promises:
                    step=self.promises.pop(i)[3];s=self.S[i]
                    assert h.prim[i]>=s.ctx+EXTRA+int((self.now-s.gen_start+1.e-8)/step)
            return super().on_hdep(hid,arg)
        def summary(self,*args):
            assert not self.promises
            return super().summary(*args)
    return Pages
def policy_for(j,p,name):
    a,b=name.split('_')
    if a=='oracle':parent=variant(j,'10early')
    elif a=='original':parent=mod.make(j,'prior','online')
    elif a=='chosen':parent=frozen(j,p)
    else:raise ValueError(a)
    return lend(parent,TURN if b=='off'else 256,b=='protect')
def experiment(arg):
    j,k,arms,tag=arg;name=f"{j['seed']}-{k}.gz";f=P/'pages'/name
    if f.exists():assert read(f)['tag']==tag;return
    b,h=stage(j,'dev',k);p=checked(j,b,h)
    rows=execute(j,k,b,h,arms,lambda a:policy_for(j,p,a))
    prev=read(P/'origin'/name)['rows']
    for a,y in [('original_off',prev['online']),('oracle_off',prev['10early']),('chosen_off',read(P/'slot'/name)['rows']['free'])]:
        assert rows[a]['detail']==y['detail']
        assert all(rows[a]['row'][key]==val for key,val in y['row'].items()if key!='arm')
    v.emit(f,dict(tag=tag,rows=rows))
if __name__=='__main__':
    variants=[a+'_'+b for a in ['original','chosen','oracle']for b in ['off','protect','lend']]
    launch('pages',variants,experiment,int(sys.argv[1]),full+['confirm.py','choice.json','pages.py'])
