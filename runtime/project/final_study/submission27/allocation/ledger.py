"""Debit late attachments and preserve the token type across interrupted decodes."""
from math import ceil
from core import select, billed as conservative

def parts(edges,lo,hi,start):
    """History up to the original prompt. Committed decode positions stay serial on resume."""
    until=hi if start is None else min(hi,max(lo,start))
    yield from edges(lo,until)
    if until<hi:yield until,hi-until,True

def billed(base,factor):
    class Ledger(conservative(base,factor)):
        def attach_group(self):
            super().attach_group()
            self.attachment_us=0
            self.recover_span_checks=0
        def edges(self,s,lo,hi):
            start=self.since.get(s.id)
            if start is not None and start<hi:
                assert hi<=s.ctx and (not self.spans[s.id] or self.spans[s.id][-1][1]<=start)
                self.recover_span_checks+=1
            yield from parts(lambda a,b:super(Ledger,self).edges(s,a,b),lo,hi,start)
        def on_chunk(self,hid,arg):
            # A held, acknowledged KV tail can join a matching prompt when its last chunk finishes.
            # The parent enforces the 30-second cap. Also enforce the arrival-credit envelope.
            j,k=arg
            if j.kind=='sb' and self.hold_ack and j.sid in self.held and j.done+k==j.n and id(j) not in self.paid_links:
                h=self.H[hid]
                dest,tag,p,n=self.held[j.sid]
                if h.run is j and not h.gone and tag is j and dest==hid and self.S[j.sid].sb==hid and self.op.get(j.sid) is j:
                    fee=ceil(1e6*ceil(n/4)*self.bill*(1+self.W['beta_pre']*int(h.ngen>0)))
                    if not self.fits(fee):
                        assert h.sb[j.sid]==p+n+512
                        h.sb[j.sid]-=n
                        self.mass-=n
                        self.discard(j.sid)
                        self.c['declined_attach']+=1
                        self.check(h)
            return super().on_chunk(hid,arg)
        def block(self,h,j,dt):
            u=ceil(1e6*dt)
            assert self.fits(u)
            self.attachment_us+=u
            self.gpu_us+=u
            return super().block(h,j,dt)
        def summary(self,*args):
            z=super().summary(*args)
            z.update(attachment_us=self.attachment_us,recover_span_checks=self.recover_span_checks)
            return z
    return Ledger
