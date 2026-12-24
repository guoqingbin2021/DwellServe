"""Read-only audit of the two policies' original failure witnesses. No replay or reselection."""
import json,gzip,collections
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parent
P=R.parent/'freeze27/github/evidence/panel'
def collect():
    rows=[]
    for f in sorted(P.glob('*.gz')):
        d=json.loads(gzip.decompress(f.read_bytes()))
        seed,k,_=f.stem.split('-')
        for name,short in [('keep_joint_marg','Joint'),('both_load_marg','Load')]:
            val=d['rows'][name]
            ledger={(h,s,c):(target,kept,reason) for s,c,h,target,kept,reason in val['diag']}
            assert len(ledger)==len(val['diag'])
            entries=iter(val['audit']['cases'])
            count=0
            for group in val['detail']:
                for e in group['loss']:
                    hist=next(entries)
                    h,s,c=group['host'],e['id'],e['call']
                    assert hist['key'][:2]==[h,s]
                    if e['kind']!='gen':continue
                    target,kept,reason=ledger[h,s,c]
                    assert e['sb']==kept
                    slack=1.-e['ttft']-e['hold']
                    flag='timely' if e['within'] else 'no_slack' if slack<-1.e-8 else 'with_ack' if kept else 'missing'
                    state='confirmed' if kept else 'pending' if hist['current'] else 'no_paid_target' if not target else 'paid_absent'
                    rows.append(dict(policy=short,k=int(k),seed=seed,host=h,session=s,call=c,status=flag,at_loss=state,
                        context=e['ctx'],age=e['n'],slack=slack,ack=kept,context_max_target=target,
                        current=hist['current'],previous_release=reason,currently_building=hist['building'],
                        initial_credit_left_us=hist['credit_us'],paid_since=hist['since'],stall=e['stall'],
                        age_seconds=e['depart']-e['start'] if e['start'] is not None else None,deadline_ok=e['within']))
                    count+=1
            assert count==val['row']['gen']
    t=pd.DataFrame(rows)
    assert len(t)==462+467+959+935
    assert len(t[(t.policy=='Joint')&(t.k==8)&(t.status=='missing')])==343
    return t
if __name__=='__main__':
    t=collect()
    t.to_csv(R/'witnesses.csv',index=False,lineterminator='\n')
    missing=t[t.status=='missing']
    print(missing.groupby(['policy','k','at_loss']).size().unstack(fill_value=0))
    print(missing[missing.at_loss=='paid_absent'].groupby(['policy','k','previous_release']).size().unstack(fill_value=0).to_string())
    print(missing.groupby(['policy','k']).initial_credit_left_us.median())
