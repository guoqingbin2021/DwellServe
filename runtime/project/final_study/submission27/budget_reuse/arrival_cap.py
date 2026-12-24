"""A common ex-ante preparation allowance. Mandatory recovery is unrestricted and counted."""
from math import ceil, inf

def constrained(base, us_per_arrival, bytes_per_arrival, pack, unit):
    if min(us_per_arrival, bytes_per_arrival) < 0:
        raise ValueError('negative quota')
    class Envelope(base):
        def attach_group(self):
            super().attach_group()
            self.credit_n = self.gpu_us = self.wire = 0
            self.hits_build = self.hits_packet = 0

        def on_sarr(self, sid, arg):
            self.credit_n += 1
            return super().on_sarr(sid, arg)

        def fits(self, us, wire=0):
            return (self.gpu_us + us <= self.credit_n * us_per_arrival
                    and self.wire + wire <= self.credit_n * bytes_per_arrival)

        def price(self, s, end):
            cost = super().price(s,end)
            if cost != inf and not self.fits(ceil(1e6 * cost)):
                self.hits_build += 1
                return inf
            return cost

        def commit(self, s, h, end):
            cost = self.price(s,end)
            if cost == inf:
                return False
            us = ceil(cost * 1e6)
            if not super().commit(s,h,end):
                return False
            self.gpu_us += us
            assert self.fits(0)
            return True

        def on_stream_send(self,sid,log):
            if not self.valid(sid,log):
                return
            k = self.segments[sid]
            us, wire = ceil(1e6 * pack[k]), self.hops * k * unit
            if not self.fits(us,wire):
                self.hits_packet += 1
                return
            super().on_stream_send(sid,log)
            if log.busy and self.valid(sid,log):
                self.gpu_us += us
                self.wire += wire
                assert self.fits(0)

        def summary(self,*args):
            z = super().summary(*args)
            assert self.credit_n == z['N'] and self.fits(0)
            assert self.billed_bytes <= self.wire and self.wire <= self.credit_n * bytes_per_arrival
            assert z['charged_network_gb'] * 1e9 <= self.wire + 1
            z['quota'] = dict(gpu_us=self.gpu_us, wire_bytes=self.wire,
                              build_reject=self.hits_build, packet_reject=self.hits_packet)
            return z
    return Envelope
