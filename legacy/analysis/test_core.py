"""Check exact support conditions against exhaustive small oracles."""
from controller import *
import random
from itertools import product
def run():
    assert not retire(13) and retire(14)
    for flag in [dict(live=False),dict(busy=True),dict(repair=True)]:assert not retire(99,**flag)
    assert not retire(4,.25,1)
    rng=random.Random(270118)
    for _ in range(10000):
        end=rng.randrange(2,200)
        p=rng.randrange(end+1)
        spans=[];a=0
        while a<end:
            b=min(end,a+rng.randrange(1,12))
            if rng.random()<.5:spans.append((a,b))
            a=b
        actual=behind(p,end,spans)
        assert actual==sum(any(l<=i<r for l,r in spans)for i in range(p,end))
        assert behind(p,end+2,spans+[(end,end+2)])>=actual
        if retire(actual):assert retire(behind(p,end+2,spans+[(end,end+2)]))
    checks=0
    for f in range(48):
        for r,d in product(range(f+1),repeat=2):
            v=reuse(f,r,d);checks+=1
            assert 0<=v<=r and v<=d and f-d>=r-v
            assert not v or f-d<r-(v-1)
    assert primary_key(1,.9,0,.9,False,3)<primary_key(1,.1,1,.01,False,4)
    for n in range(20):
        for f in range(32):
            z=-target_key(f,0,n,0,1,0,0.,.1,0)[1]
            assert (n+1)*z<=f<(n+1)*(z+1)
    print('PASS 10000 histories,',checks,'local shortfalls and 640 growth bounds')
if __name__=='__main__':run()
