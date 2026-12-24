"""Explain the limit of keeping the same receiver under fixed exposure and surviving reservations."""
from pathlib import Path
import pandas as pd,numpy as np,math,json,sys
from plan import R
def main(folder):
    q=R/folder
    df=pd.read_csv(q/'annotated.csv')
    summary=[];classes=[];large=[]
    for (a,k),g in df.groupby(['policy','k']):
        late=g[~g.deadline_ok];z=late[late.status=='missing'];paid=z[z.at_loss=='paid_absent']
        parts=paid[paid.taken_over==0].copy()
        assert ((parts.last_ack>0)|(parts.have_prior==0)).all()
        assert all(parts.pin_fit<=parts.timing) and all(parts.timing<=parts.at_risk_fit)
        for cause,r in parts.groupby('reason'):
            classes.append(dict(policy=a,k=k,release=cause,removed=len(r),within_same_turn=r.prev_match.sum(),
                different_primary=r.change_primary.sum(),old_alive=r.old_live.sum(),promotable=r.space.sum(),
                with_ack=r.at_risk_fit.sum(),optimistic_service=r.timing.sum(),no_evictions=r.pin_fit.sum(),
                seconds_median=r.since_drop.median(),length_median=r.last_ack.median()))
        # The old placement and remaining primary workloads are fixed. Even giving the
        # receiver an entire, error-free copy and zero replay time cannot fix an
        # absent receiver or physical capacity deficit. This is not a new system score.
        n=len(g);ok=int(g.deadline_ok.sum());need=max(0,math.floor(.60*n)+1-ok)
        available=int(parts.space.sum())
        progress=int(parts.at_risk_fit.sum())
        noqueue=int(parts.timing.sum())
        clean=int(parts.pin_fit.sum())
        summary.append(dict(policy=a,k=k,events=n,timely=ok,needed_for_above60=need,
            total_miss=len(late),insufficient=(late.status=='no_slack').sum(),
            existing=(late.status=='with_ack').sum(),missing=len(z),never=(z.at_loss=='no_paid_target').sum(),
            pending=(z.at_loss=='pending').sum(),not_on_card=len(paid),primary_again=int(paid.taken_over.sum()),
            removed=len(parts),receiver_available=int(parts.old_live.sum()),no_space=int(parts.old_live.sum()-available),
            physical_only=available,prior_ack_and_physical=progress,no_queue_model=noqueue,
            no_extra_eviction=clean,upper_existing_only_pct=100*(ok+available)/n,
            shortfall=max(0,need-available),same_turn=int(parts.prev_match.sum()),
            median_drop_s=parts.since_drop.median(),distinct_keys=parts[['seed','session']].drop_duplicates().shape[0]))
        for _,r in z.iterrows():
            if r.at_loss=='no_paid_target':c='no_prior_payment'
            elif r.at_loss=='pending':c='not_confirmed'
            elif r.taken_over:c='already_promoted'
            elif not r.old_live:c='unavailable'
            elif not r.space:c='no_room'
            elif not r.have_prior:c='no_128_block'
            elif not r.timing:c='suffix_too_long'
            elif not r.pin_fit:c='additional_space_needed'
            else:c='potential_reuse'
            large.append(dict(policy=a,k=k,seed=r.seed,session=r.session,call=r.call,host=r.host,reason=c))
    for name,t in [('frontier',summary),('releases',classes),('loss_witnesses',large)]:
        pd.DataFrame(t).to_csv(q/(name+'.csv'),index=False,float_format='%.11g',lineterminator='\n')
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main(sys.argv[1])
