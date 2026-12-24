"""Receiver-aware KV policy. Strict sequential restore, no change in service or accounting."""
from collections import Counter
from profile_cost import factor

def controller(build,arm):
    mode=set(arm.split('_'))
    rule=next((x for x in ['moment','fixed','risk','keep','off'] if x in mode),'filter')
    version=next((x for x in ['locked','nolend','noearly','fifo','rank']if x in mode),'pool')
    base=build(version+'.'+rule)
    class Policy(base):
        rightsize='fit' in mode
        def attach_group(self):
            super().attach_group()
            self.flow=Counter()
            self.tracked={}
        def max_passes(self):
            if 'burst' in mode:return max(1,len(self.live))
            return 1
        def feasible(self,s):
            if s.sb is None or s.sb not in self.live:return False
            h=self.H[s.sb]
            if s.sb_len==s.ctx:return True
            j=self.op.get(s.id)
            return s.sb_busy and j is not None and j.p0+j.n==s.ctx and s.id in h.sb
        def on_stream_send(self,i,log):
            if not self.valid(i,log):return
            s=self.S[i];h=self.H[log.target]
            floor=self.rate*(factor(1,s.ctx)if h.ngen else 1.)
            ok=self.feasible(s)
            left=self.admission_slack(s)-min(self.delays)
            if not ok and 'chain' in mode:return
            previous=self.wire
            super().on_stream_send(i,log)
            if self.wire>previous and self.scoring():
                k=self.segments[i]
                self.flow['sent']+=k
                self.flow['broken']+=k*int(not ok)
                self.flow['slow']+=k*int(left<floor)
                self.flow['failed_slot']+=k*int(self.free(h,True)<12512)
                self.flow['future_only']+=k*int(left<floor or not ok)
                self.flow['missing_input']+=k*int(s.sb_len<s.ctx)
                self.flow['risk_sum']+=k*self.p(self.H[s.host])
                self.flow['packet_'+str(k)]+=k
                if i not in self.tracked:self.tracked[i]=[0,log]
                self.tracked[i][0]+=k
        def finalize(self,i,reason):
            if i not in self.tracked:return
            n,log=self.tracked.pop(i)
            self.flow['end_'+reason]+=n
            self.flow['acked']+=min(log.length,n)
        def on_gend(self,i,ep):
            s=self.S[i]
            if s.epoch==ep and s.state=='gen' and self.now>=s.gen_end-1.e-8 and i in self.tracked:
                k=self.tracked[i][1].length
                self.finalize(i,'uncaught' if s.gen_o-k>13 else 'partial' if s.sb_len<s.ctx else 'full')
            return super().on_gend(i,ep)
        def drop_sb(self,s):
            self.finalize(s.id,'drop')
            return super().drop_sb(s)
        def session_lost(self,s,h):
            if s.state=='gen' and self.scoring():
                log=self.books.get(s.id)
                self.flow['risk_fault']+=self.p(h)
                if log and log.length:
                    hb=self.H[s.sb]
                    lag=log.count(self.now)-log.length
                    self.flow['positive_ack']+=1
                    self.flow['ack_slot']+=int(self.free(hb,True)>=12512)
                    self.flow['ack_prompt']+=int(s.ctx==s.sb_len)
                    self.flow['ack_lag']+=int(lag*self.rate<=self.admission_slack(s)-min(self.delays))
                    self.flow['ack_2']+=int(self.segments[s.id]==2)
            self.finalize(s.id,'failure')
            return super().session_lost(s,h)
        def summary(self,*a):
            z=super().summary(*a)
            z['flow']=dict(self.flow)
            assert sum(v for k,v in self.flow.items() if k.startswith('end_'))==self.flow['sent']
            assert abs(self.flow['sent']*2*147456-z['charged_network_gb']*1e9)<10
            return z
    if 'roll' in mode:
        from rolling import extend
        return extend(Policy)
    return Policy
