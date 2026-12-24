"""Reject price discounts on offers that are not yet confirmed. Reclaim demonstrably useless suffix work."""
def safe(base,terminal=True,throttle=False):
    class Safe(base):
        def doomed(self,s,end):
            # Every subsequent call must compact if this prompt alone is already at 9000.
            # Only skip if even an uninterrupted earliest detection misses this call.
            if end<self.W['agent_ctx_cap']*3//4:return False
            if s.state=='gen':return self.admission_slack(s)<=min(self.delays)
            if s.state=='queued':return self.now-s.call_t+self.g.t_replay(end-s.ctx,s.ctx)+min(self.delays)>self.W['slo']
            return False
        def price(self,s,p):
            if terminal and self.doomed(s,p):
                self.meter_stats['terminal_blocks']+=1
                return float('inf')
            return super().price(s,p)
        def select_size(self,s):
            if terminal and self.doomed(s,s.ctx):
                self.meter_stats['terminal_turns']+=1
                return 0
            return super().select_size(s)
        def rank_receiver(self,h,s,hp,amt):
            if not throttle or s.sb is not None:return super().rank_receiver(h,s,hp,amt)
            # One actual first-wave service per receiver, even for an empty target.
            rivals=any(self.S[i].host==hp.id for i in h.sb)
            return (rivals,)+super().rank_receiver(h,s,hp,amt)
    return Safe
