"""One decode handoff per foreground prefill, one contiguous interval of whole prompt blocks."""
def select(costs,slack,available,guard,rule='min'):
    n=len(costs)
    runtime=sum(y for x,y in costs)
    if rule=='share' or runtime<=slack or available<=0:return None
    assert guard>=0 and all(0<x<=y+1e-9 for x,y in costs)
    ok=[]
    for i in range(n):
        debit=saving=0.
        for j in range(i+1,n+1):
            x,y=costs[j-1]
            debit+=x;saving+=y-x
            if debit>available:break
            if runtime+guard-saving>slack:continue
            if rule=='whole' and (i or j!=n):continue
            if rule=='suffix' and j!=n:continue
            ok.append((debit,-saving,i,j))
    if not ok:return None
    debit,neg,i,j=min(ok)
    return dict(start=i,end=j,debit=debit,finish=runtime+guard+neg)

