"""Receiver reclaims a speculative third slot after exactly one interrupted turn.
The borrower retains only the public ID history if safe growth fails at the boundary."""
from sealed import *
import elastic,rescue
from elastic import safe,FULL,TURN,EXTRA
from contextlib import ExitStack
def physical(h,i,request):
    return (0<request<=FULL and len(h.prim.keys()|{i})<=3 and
        sum(h.prim.values())-h.prim.get(i,0)+request<=26000)
def conditional(parent,enabled):
    if not enabled:return parent
    class OneTurn(parent):
        def attach_group(self):
            self.guest={}
            super().attach_group()
        def on_window_close(self,a,b):
            # Only the visible frozen requests can borrow an otherwise unsafe slot.
            allow={s.id for s,h in self.pending if s.state=='intr' and s.sb in self.live and s.sb_len}
            def check(h,i,n):
                if i in allow and (self.S[i].sb==h.id or self.claim==h.id):
                    return physical(h,i,n)
                return elastic_original(h,i,n)
            elastic_original=elastic.fits
            with patch.object(elastic,'fits',check),patch.object(rescue,'fits',check):
                return super().on_window_close(a,b)
        def reserve(self,h,s,tok):
            # Reductions on a busy node preserve the outstanding guest's right to finish.
            if not safe(list(h.prim.values())) and s.id in h.prim and s.state=='think' and s.id not in self.incoming:
                before=h.prim[s.id]
                original=elastic.fits
                def check(b,i,n):
                    if b is h and i==s.id:return n<=before and physical(h,i,n)
                    return original(b,i,n)
                with patch.object(elastic,'fits',check):super().reserve(h,s,tok)
            else:super().reserve(h,s,tok)
            if not safe(list(h.prim.values())):
                if self.routing and self.claim==h.id and s.state=='intr':
                    assert len(h.prim)==3 and s.kv>0 and h.prim[s.id]>=s.ctx+EXTRA
                    self.guest[s.id]=h.id;self.seal['leased']+=1
                assert h.id in self.guest.values() and sum(h.prim.values())<=26000
        def release_primary(self,h,i):
            if self.guest.get(i)==h.id:self.guest.pop(i)
            return super().release_primary(h,i)
        def on_hdep(self,hid,arg):
            for i,h in list(self.guest.items()):
                if h==hid:self.guest.pop(i)
            return super().on_hdep(hid,arg)
        def on_gend(self,i,ep):
            s=self.S[i]
            last=i in self.guest and s.state=='gen' and ep==s.epoch
            ans=super().on_gend(i,ep)
            if last and i in self.guest:
                h=self.H[self.guest.pop(i)]
                assert s.state=='think' and s.host==h.id and i in h.prim and s.rec is None and not s.hit
                if not safe(list(h.prim.values())):
                    self.drop_sb(s);self.release_primary(h,i)
                    s.host=None;s.kv=0
                    self.seal['parked']+=1
                    assert safe(list(h.prim.values()))
                    self.progress()
            return ans
        def summary(self,*a):
            assert not self.guest
            return super().summary(*a)
    return OneTurn
