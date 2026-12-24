"""Admission and expiry tests for one contiguous standby. Standalone Python. Times are seconds."""
from dataclasses import dataclass
import math

def serial_gap(ranges,confirmed,context):
    """Only generated positions in [confirmed,context). Already emitted ranges are disjoint."""
    stop=0;missing=0
    for a,b in ranges:
        if not stop<=a<=b:raise ValueError("Expected sorted disjoint ranges")
        stop=b
        if b>confirmed and a<context:
            missing+=max(0,min(b,context)-max(a,confirmed))
    return missing

def discardable(ranges,confirmed,context,serial_step,extension_cap,*,active,busy):
    """The certificate is for the current extension rule, not a hard service-time bound."""
    if not active or busy:return False
    if not (0<=confirmed<=context and 0<serial_step<math.inf and 0<extension_cap<math.inf):
        raise ValueError("Invalid extent or extension cost")
    return serial_gap(ranges,confirmed,context)*serial_step>extension_cap

@dataclass(frozen=True,slots=True)
class Receiver:
    node:int
    room:int                   # free positions including all current allocations in the accounting
    replicas:int
    promotion_slots:int       # primary-size slots after reclaiming all standby space
    same_source:int
    decoders:int
    queue_seconds:float
    exit_risk:float
    def score(self,amount):
        if amount<=0 or self.room<amount or self.promotion_slots<1:
            raise ValueError("Pre-filter memory and promotion constraints")
        growth=(self.room-amount)//(self.replicas+1)
        return (self.same_source>=self.promotion_slots,-growth,self.decoders,self.queue_seconds,self.exit_risk,self.node)
def allocate(candidates,amount):
    """Rank feasible fresh receivers, never move a retained standby."""
    return min(candidates,key=lambda d:d.score(amount),default=None)
def offer(*,new,delta,memory,cost,work,credit):
    return delta>0 and (not new or credit>=1) and delta+512*int(new)<=memory and 0<=cost<=work and math.isfinite(cost)

