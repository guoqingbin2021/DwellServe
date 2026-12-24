"""Paired, shape-level estimates. Use the second matrix once for timing generalization."""
import sys,math,json
import pandas as pd
import numpy as np
from plan import R,sha
def write(d,p):
    if isinstance(d,list):d=pd.DataFrame(d)
    d.to_csv(p,index=False,lineterminator='\n',float_format='%.11g')
def main(out):
    q=R/out
    df=pd.read_csv(q/'pairs.csv')
    f=pd.read_csv(q/'front.csv')
    s=pd.read_csv(q/'steps.csv')
    assert len(df)==72 and len(f)==108 and not df.duplicated(['id','kind']).any()
    assert len(df[['pair','phase']].drop_duplicates())==36
    assert df.groupby(['pair','kind']).card.nunique().eq(2).all()
    assert df.groupby('pair')[['ctx','x','n','b','tick']].nunique().max().max()==1
    assert (df[df.kind=='cold'].ack==0).all()
    assert (df.timely==((df.pause<=1.)&df.correct)).all()
    for col in ('b','ctx','n','x','tick'):
        assert df.groupby('id')[col].nunique().max()==1
    outcome=[];contrasts=[]
    rng=np.random.default_rng(20261223)
    def match(z,label):
        warm=z.query("kind=='warm'").set_index('id').sort_index()
        cold=z.query("kind=='cold'").set_index('id').sort_index()
        assert list(warm.index)==list(cold.index)
        assert np.max(abs(warm.detect-cold.detect))<1e-7
        for k,t in [('warm',warm),('cold',cold)]:
            outcome.append(dict(sample=label,kind=k,n=len(t),correct=t.correct.sum(),paired_fg=t.fg_equal.sum(),
              timely=t.timely.sum(),cut_only=t.cut_timely.sum(),notice295=t.notice295.sum(),
              median_first=t.ttft.median(),median_detect=t.detect.median(),median_cut=t.cut.median(),
              median_pause=t.pause.median(),p95_pause=t.pause.quantile(.95),
              ack_nonzero=(t.ack>0).sum(),ack_none=(t.ack==0).sum(),
              full_input=(t.ack>=t.ctx).sum(),mean_coverage=(t.ack/(t.ctx+t.n)).mean(),
              useful_128=(t.kept>0).sum(),actual_demand=t.fg_steps.sum(),med_step_s=t.fg_steps_s.median(),
              added_late=t.fg_over1.sum(),fg_count=t.b.sum(),all_late=t.total_curr_miss.sum(),
              at_risk=(t.startup_margin<0).sum(),med_p99=t.fg_p99.median(),max_gap=t.fg_max.max(),
              late_gaps=(t.fg_max>1).sum(),postcut=t.postcut.sum()))
        for name,w0,c0 in [('success_pp',100*warm.timely,100*cold.timely),
                            ('time_saved_s',cold.pause,warm.pause),('receiver_tokens_per_s',warm.fg_steps_s,cold.fg_steps_s),
                            ('foreground_late',warm.fg_over1,cold.fg_over1),
                            ('total_late',warm.total_curr_miss,cold.total_curr_miss),
                            ('p99_gap_s',warm.fg_p99,cold.fg_p99)]:
            x=w0-c0
            agg=pd.DataFrame(dict(delta=x,shape=warm.pair)).groupby('shape').delta.mean().to_numpy()
            # For pooled results, the two trials at a shape are always resampled together.
            boot=agg[rng.integers(len(agg),size=(30000,len(agg)))].mean(axis=1)
            low,hi=np.quantile(boot,[.025,.975])
            contrasts.append(dict(sample=label,metric=name,n_pairs=len(x),shapes=len(agg),mean=x.mean(),
                 median=x.median(),low95=low,high95=hi,positive=(x>0).sum(),negative=(x<0).sum(),tie=(x==0).sum()))
    match(df,'all')
    for col in ('phase','b','ctx','n'):
        for value,rows in df.groupby(col):match(rows,f'{col}={value}')
    write(outcome,q/'outcomes.csv');write(contrasts,q/'contrasts.csv')
    rank=[]
    for label,r in [('both',df)]+list(df.groupby('phase')):
        a=r[r.kind=='warm'].set_index('id')
        b=r[r.kind=='cold'].set_index('id')
        for pred in ['raw','fit']:
            hit=(a[pred+'_ready']<b[pred+'_ready'])
            rank.append(dict(sample=label,model=pred,n=len(a),predicted_faster=hit.sum(),observed_faster=(a.pause<b.pause).sum(),
                predicted_timely=a[pred+'_decision'].sum(),actual_timely=a.timely.sum(),predicted_cold=b[pred+'_decision'].sum(),
                actual_cold=b.timely.sum(),confirmed_mae=abs(a.ack-a[pred+'_ack']).mean(),
                confirmed_match=(a.ack==a[pred+'_ack']).sum()))
    write(rank,q/'ranking.csv')
    errors=[]
    for phase in ('cal','test'):
        for label in ('warm','cold','both'):
            t=df[df.phase==phase]
            if label!='both':t=t[t.kind==label]
            for actual,pred in [('dispatch_to_token','fixed_cost'),('dispatch_to_token','conditional_fit'),
                    ('dispatch_to_token','interleaved'),('dispatch_to_token','interleaved_fit'),
                    ('cut','raw_cut'),('cut','fit_cut'),('pause','raw_ready'),('pause','fit_ready'),
                    ('ttft','raw_first'),('ttft','fit_first'),('decode','raw_decode'),('decode','fit_decode'),
                    ('detect','raw_notice'),('detect','fit_notice')]:
                x=t[actual];y=t[pred]
                dif=(y-x)
                rate=abs(dif)/x
                assert (x>0).all()
                errors.append(dict(phase=phase,kind=label,measure=actual,model=pred,n=len(t),
                      med_observed=x.median(),med_estimate=y.median(),mae=abs(dif).mean(),
                      median_bias=dif.median(),median_abs_pct=100*rate.median(),p90_abs_pct=100*rate.quantile(.90),
                      within20=(rate<=.2).sum(),disagree=((y<=1)!=(x<=1)).sum(),
                      optimistic=((y<=1)&(x>1)).sum(),pessimistic=((y>1)&(x<=1)).sum()))
    write(errors,q/'errors.csv')
    cost=s.groupby(['phase','id','b'],as_index=False).agg(pairs=('extra','size'),increment=('extra','sum'),bill=('quote','sum'),mixed=('mixed','sum'),ordinary=('plain','sum'))
    cost['ratio']=cost.increment/cost.bill
    cost['mean_ms']=1000*cost.increment/cost.pairs
    cost['quote_ms']=1000*cost.bill/cost.pairs
    write(cost,q/'costs.csv')
    labels=df[df.kind=='warm'].copy()
    labels['prep']=np.select([labels.ack==0,labels.ack<labels.ctx],['none','partial'],default='input_or_more')
    group=labels.groupby('prep').agg(n=('id','size'),warm=('timely','sum'),median=('pause','median'),extra_acks=('postcut','sum'))
    group['cold']=df[df.kind=='cold'].set_index('id').join(labels.set_index('id')[['prep']]).groupby('prep').timely.sum()
    write(group.reset_index(),q/'covered.csv')
    print(pd.DataFrame(outcome).head(2).to_string(index=False))
    print(pd.DataFrame(errors).query("phase=='test' and kind=='both' and measure in ('pause','cut')")[['measure','model','mae','median_abs_pct','disagree']].to_string(index=False))
if __name__=='__main__':main(sys.argv[1])
