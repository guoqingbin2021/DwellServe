import random,itertools
from exchange_rule import choose
def exhaustive(table):
    best=None
    for h,demand,donors,key in table:
        assert demand>0 and len(donors)==len(set(a for a,b in donors))
        for n in range(1,len(donors)+1):
            for subset in itertools.combinations(donors,n):
                amount=sum(x[1]for x in subset)
                if amount<demand:continue
                candidate=(amount,n,tuple(key),h,tuple(sorted(x[0]for x in subset)))
                if best is None or candidate<best:best=candidate
    return None if best is None else [best[3],list(best[4])]
def audit():
    rng=random.Random(317)
    for t in range(2000):
        case=[[i,rng.randint(1,1000),[[j,rng.randint(1,250)] for j in range(rng.randint(0,8))],[rng.randint(0,1),i]] for i in range(rng.randint(0,3))]
        assert exhaustive(case)==choose(case)
