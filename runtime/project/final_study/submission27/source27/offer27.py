"""Pre-generation admission for a complete prefix. Only current offers and historical forecasts.
All other placement, receiver priority, packet metering and safety rules are inherited.
"""
from matrix import trials
from service import profile
import math
def repair(j,mode):
    assert mode in ('immediate','leader','share','rankcost','opportunity','safe','budget','plain')
    class Event(trials(j,'000early')):
        def permit_context(self,s,source,end):
            if s.state!='queued':return False
            if s.sb is not None:return True
            if mode=='plain':return True
            r=self.p(source)
            if r<=0:return False
            peers=[self.p(h)for h in self.live.values()if h.present and not h.leaving and h.prim]
            if not peers:return False
            if mode=='immediate':return len(peers)*r>=sum(peers)
            if mode=='leader':return r>=max(peers)
            # No admission for an old serial hole longer than one second, even with a free server.
            gap=sum(b-a for a,b in self.spans.get(s.id,()) if a<end)
            if gap*self.rate>self.W['slo']:return False
            if mode=='safe'and (self.admit_q or self.now-s.call_t+self.g.t_replay(end-s.ctx,s.ctx)+min(self.delays)+self.rate>1):return False
            # Observe current input only. Evaluate a 512-position continuation in common units
            # of the two arrival-credit accounts. Every actual byte and chunk is still billed.
            cq=3068456;wq=96561068
            slack_g=(self.credit_n*cq-self.gpu_us)/cq
            slack_w=(self.credit_n*wq-self.wire)/wq
            prefix_us=(self.g.t_replay(end)+gap*self.rate)*1e6
            seg_us=math.ceil(profile()[4]*1.e6)/4
            q=512
            fee_g=(prefix_us+q*seg_us)/cq
            fee_w=q*294912/wq
            pressure=max(self.gpu_us/cq,self.wire/wq)/max(self.credit_n,1)
            if mode=='share':
                return r>=sorted(peers)[max(0,len(peers)-max(1,math.ceil(.10*len(peers))))]
            # Only test a new commitment against the current reserve. No lookahead borrowing.
            if mode=='budget' and min(slack_g/fee_g,slack_w/fee_w)<1:return False
            if mode=='budget':return r>=max(peers)
            # One-step online Lagrange test. Price each normalized resource by its
            # current debit fraction. The soft reservation is increased as the buffer shrinks.
            risk=sum(peers)/len(peers)
            pg=self.gpu_us/max(self.credit_n*cq,1);pw=self.wire/max(self.credit_n*wq,1)
            marginal=(fee_g*pg+fee_w*pw)/max(.01,pg+pw)
            reference=((.5e6+q*seg_us)/cq*pg+fee_w*pw)/max(.01,pg+pw)
            weight=(.1+marginal)/(.1+reference)
            if mode=='rankcost':return r>=max(peers)*weight
            # Prefer longer remaining context at the same risk. Discarded context cannot pay back.
            span=min(1.,max(0.,(9000-end)/6500))
            multiplier=.85+1.4*max(0.,(pressure-.65)/.35)
            return r*(.5+.5*span)>=risk*weight*multiplier
        def optimise(self):
            # A new input triggers the offer. No polling or late reconstruction between turns.
            return
    return Event
