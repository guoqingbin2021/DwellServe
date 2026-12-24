"""Lifted reserve optimization for a discontinuous nondecreasing future value."""
import math,warnings
import numpy as np
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import csc_matrix
from scheduler import require
from frontier import audit


def lift(groups,cap,future,scale,timeout=1.0):
    W,M,C=cap
    require(all(int(v)==v for v in future) and all(a<=b for a,b in zip(future,future[1:])),"integer nondecreasing reserve")
    bids=[b for row in groups for b in row if b.value and b.work<=W and b.mem<=M and b.new<=C]
    levels=[(j*scale,int(z)) for j,z in enumerate(future) if j*scale<=W and (not j or z>future[j-1])]
    end=len(bids)+len(levels)
    rr=[];cc=[];values=[]
    lower=[0.,0.,0.,1.]
    upper=[W,M,C,1.]
    price=[]
    idx={}
    def cell(i,j,v):
        if v:rr.append(i);cc.append(j);values.append(float(v))
    for j,b in enumerate(bids):
        for k in [("sid",b.sid),("gpu",b.dest)]:
            if k not in idx:
                idx[k]=len(upper)
                lower.append(0.);upper.append(1.)
            cell(idx[k],j,1)
        cell(0,j,b.work);cell(1,j,b.mem);cell(2,j,b.new)
        price.append(-float(b.value))
    for j,(w,v) in enumerate(levels,len(bids)):
        cell(3,j,1)
        cell(0,j,w)
        price.append(-float(v))
    A=csc_matrix((values,(rr,cc)),shape=(len(lower),end))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected.*")
        res=milp(price,integrality=np.ones(end),bounds=Bounds(0.,1.),
                 constraints=LinearConstraint(A,lower,upper),
                 options=dict(time_limit=timeout,mip_rel_gap=0.,threads=1,random_seed=1))
    if res.status!=0 or res.x is None or res.mip_dual_bound is None:
        return None
    require(np.max(np.abs(np.rint(res.x)-res.x))<1e-5,"fractional answer")
    path=tuple(b for j,b in enumerate(bids) if res.x[j]>.5)
    key=audit(path,groups,cap,future,scale)
    require(abs(key[0]+res.fun)<1e-3 and -res.mip_dual_bound-key[0]<.49,"unclosed primary objective")
    return path,key

