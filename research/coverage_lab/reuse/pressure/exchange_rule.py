"""One blocked receiver request. Return exact least footprint, fewest donors, lowest IDs."""
def cover(extra,donors):
    assert extra>0
    rows=sorted(donors)
    if sum(n for sid,n in rows)<extra:return None
    table={0:()};win=None
    for sid,n in rows:
        assert n>0
        for a,ids in list(table.items()):
            h=a+n;path=ids+(sid,)
            if h>=extra:
                k=h,len(path),path
                if win is None or k<win:win=k
            elif h not in table or (len(path),path)<(len(table[h]),table[h]):table[h]=path
    return win
def choose(records):
    choices=[]
    for host,need,donors,rank in records:
        sol=cover(need,donors)
        if sol:
            n,k,ids=sol
            choices.append(((n,k,tuple(rank),host,ids),host,ids))
    if not choices:return None
    _,h,v=min(choices)
    return [h,list(v)]
