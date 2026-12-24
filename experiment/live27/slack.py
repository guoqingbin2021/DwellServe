"""Diagnostic upper envelope with the actual final turn length. Never visible to an online policy."""
import json,gzip,hashlib,sys
from functools import lru_cache
from pathlib import Path
import pandas as pd
from plan import R
from counterclock import ARCH
@lru_cache(4)
def histories(seed,k):
    d=json.loads(gzip.decompress((ARCH/f'runtime/project/final_study/submission27/freeze27/inputs/{seed}.gz').read_bytes()))
    a=d['requests']
    size=(len(a)*k+4)//8
    key=lambda i:hashlib.sha256(f'cap27|{seed}|{i}'.encode()).hexdigest()
    return [a[i][1]for i in sorted(sorted(range(len(a)),key=key)[:size])]
def main(folder):
    q=R/folder;t=pd.read_csv(q/'annotated.csv')
    rows=[]
    for s in t.itertuples(index=False):
        if s.status!='missing' or not s.old_live:continue
        seq=histories(s.seed,s.k)[s.session]
        ctx=0
        for i,(x,o,_,reset,_) in enumerate(seq):
            if reset:ctx=0
            ctx+=x
            if i==s.call:break
            ctx+=o
        assert i==s.call and ctx+3512==s.claim and ctx<=s.context and s.context+s.age<=ctx+o,(s.seed,s.session,s.call,x,o,ctx,s.context,s.age)
        slack=s.slot_free-s.context-s.age-512
        claim=ctx+o+512
        assert claim<=s.claim
        rows.append(dict(policy=s.policy,k=s.k,seed=s.seed,session=s.session,call=s.call,
                released_by=s.reason,live_context=s.context+s.age,prior_ack=s.last_ack,
                full=s.space,spare_now=slack,shortfall=s.claim-s.slot_free,known_tail=claim-s.context-s.age-512,
                fit_now=int(slack>=1),fit128=int(slack>=128),fit_to_end=int(s.slot_free>=claim),
                can_store=int(s.storage_free>=s.last_ack+512 and s.pool_room>=s.last_ack+512),
                fast=int(bool(s.have_prior)and s.optimistic_service<=s.slack)))
    d=pd.DataFrame(rows)
    d.to_csv(q/'memory_witnesses.csv',index=False,lineterminator='\n')
    for (a,k),g in d.groupby(['policy','k']):
        z=g[g.full==0]
        print(a,k,'blocked',len(z),'median deficit',z.shortfall.median(),'fit 1/128/oracle/store',
            [z[l].sum()for l in ('fit_now','fit128','fit_to_end','can_store')],
            'oracle and service',sum(z.fit_to_end*z.fast))
if __name__=='__main__':main(sys.argv[1])
