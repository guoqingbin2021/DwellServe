"""Post hoc contrasts. Run from release root. All comparisons pair whole calendar dates."""
from pathlib import Path
import argparse,hashlib,json,gzip
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
BASE=R.parent
PACK=(BASE/'evidence/panel').exists()
P=(BASE if PACK else BASE/'freeze27/github')/'evidence/panel'
LIVE=BASE/'experiment/live27' if PACK else BASE/'live27'
def save(df,name):
    df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g',lineterminator='\n')
    return df
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(gzip.decompress(p.read_bytes()))
arms={'keep_joint_marg':'Joint','both_load_marg':'Load','hazard':'Standalone','keep_joint_gross':'J-g','both_load_gross':'L-g'}
S=['Joint','Load']
def calibration():
    arr=[]
    for v in json.loads((R/'inputs/fullcost.json').read_bytes()):
        assert all(all(c) for c in v['checks']) and len(v['times'])==3
        a,b,c=np.array(v['times']).T
        arr.append(dict(streams=v['b'],positions=v['positions'],fg=np.median(a),mixed=np.median(b),
            added=np.median(b-a),isolated=np.median(c),saving_pct=100*(1-np.median(b-a)/np.median(c))))
    w=save(pd.DataFrame(arr),'constant_work')
    assert len(w)==6
    np.testing.assert_allclose(w.saving_pct,pd.read_csv(R/'inputs/cost_trials.csv').cost_drop)
    rows=[]
    for p in sorted((LIVE/'measured').glob('[0-9][0-9][0-9].json')):
        z=json.loads(p.read_bytes());j=z['job']
        for kind in ('cold','warm'):
            run=z[kind];stamps=np.array(run['stamps'][1:])
            assert run['correct'] and z['matched_commit'] and run['continuation']==z['expected']
            first=np.array(run['first']);b=j['b'];assert b==len(first)
            for phase,moments in [('pre',stamps[stamps<=z['cut']]),('all',stamps)]:
                gathered=np.concatenate([np.diff(np.r_[t,moments]) for t in first])
                assert gathered.min()>0
                sec=z['cut']-z['t0'] if phase=='pre' else moments[-1]-z['t0']
                q=np.percentile(gathered,[50,95,99])*1000
                rows.append(dict(episode=j['id'],shape=j['pair'],split=j['phase'],streams=b,
                    mode=kind,window=phase,obs=len(gathered),start_to_last_s=sec,
                    aggregate_gap_tokens_s=len(gathered)/sec,steps_s=len(moments)/sec,
                    mean_TPOT_ms=1000*gathered.mean(),p50_ms=q[0],p95_ms=q[1],p99_ms=q[2],
                    max_ms=gathered.max()*1000,timely=int(run['pause_s']<=1),pause_ms=run['pause_s']*1000,
                    cut_ms=run['cut_s']*1000,age=j['n'],ack=run['at_cut']))
    d=save(pd.DataFrame(rows),'foreground_episodes')
    assert len(d)==144
    pairs=pd.read_csv(LIVE/'results/pairs.csv').set_index(['id','kind'])
    for v in d.itertuples():
        f=pairs.loc[(v.episode,v.mode)]
        if v.window=='pre':assert abs(f.fg_steps_s-v.steps_s)<1.e-6
        else:assert abs(v.p99_ms-f.fg_p99*1000)<1.e-5
    stats=d.groupby(['window','mode'])[['steps_s','aggregate_gap_tokens_s','mean_TPOT_ms','p50_ms','p95_ms','p99_ms','max_ms','pause_ms','cut_ms']].median()
    save(stats.reset_index(),'foreground_medians')
    assert d.query("window=='all'").groupby('mode').timely.sum().tolist()==[5,25]
    print(stats.round(3).to_string())
    a=pd.read_csv(R/'inputs/memory_days.csv')
    fields=['cohort','k','mem','seed']
    assert a.groupby(fields).size().eq(2).all()
    assert a.groupby(fields)[['digest','timing','N']].nunique().eq(1).all().all()
    m=a.groupby(['cohort','k','mem','arm'])[['N','A','D','A_drain','gen','gen_ok','onsite','exposed_exits']].sum()
    m['T']=100*m.onsite/m.exposed_exits
    save(m.reset_index(),'memory_cells')
    diff=m.xs('risk',level=3)-m.xs('load',level=3)
    assert len(diff)==16 and (diff.D<0).all() and (diff.A>0).all()
    save(diff.reset_index(),'memory_gaps')
def detailed(k,policy,y,counts,exits):
    r=y['row'];s=y['seal']
    ev=[e for e in y['detail'] if e['loss']]
    tags=dict(k=k,policy=policy,seed=r['seed'],site=r['site'],day=r['day'])
    for e in ev:
        n=len(e['loss']);ok=sum(t['within']for t in e['loss'])
        exits.append(dict(**tags,host=e['host'],depart=e['loss'][0]['depart'],affected=n,ok=ok,fraction=ok/n))
    assert len(ev)==r['exposed_exits']
    assert abs(sum(sum(t['within'] for t in e['loss'])/len(e['loss']) for e in ev)-r['onsite'])<1.e-7
    a=[t for e in ev for t in e['loss'] if t['kind']=='gen']
    assert r['gen']==len(a) and r['gen_ok']==sum(t['within'] for t in a)
    assert all(t['within']==(t['ttft']+t['stall']<=1.) for t in a)
    assert r['N']==len(y['mask'])==r['completed'] and r['peak']<=26000
    assert r['gpu_us']<=3068456*r['N'] and s['ids_all']<=96561068*r['N']
    for b,f in enumerate(['A','D','A_drain','all_D']):
        assert r[f]==sum(bool(z&(1<<b))for z in y['mask'].values())
    bad={t['id']for t in a if not t['within']}
    p={f:r[f] for f in 'N gen gen_ok A D E A_drain onsite exposed_exits mean_mem gpu_us wait99 wait1'.split()}
    p.update(tags,unique_late=len(bad),ready=sum(t['sb']>0 for t in a),
             promoted=sum(t['promoted']for t in a),no_ack_ok=sum(t['sb']==0 and t['within']for t in a),
             ready_promoted=sum(t['sb']>0 and t['promoted'] for t in a),ready_promoted_ok=sum(t['sb']>0 and t['promoted'] and t['within'] for t in a),
             promoted_ok=sum(t['promoted'] and t['within']for t in a),id_bytes=s['ids_all'])
    if counts is not None:
        p.update(ordered=counts['ordered'],completed_positions=counts.get('mix_ack',0)+counts.get('serial_ack',0),
            mixed_ack=counts.get('mix_ack',0),serial_ack=counts.get('serial_ack',0),
            mixed_extra_s=s.get('actual_extra',0),stream_s=s.get('front_pause',0),
            serial_s=counts.get('serial_dispatched_s',0),serial_until_exit_s=counts.get('serial_until_exit_s',0),
            useful=s.get('meter_useful',0),seen=s.get('meter_seen',0))
        assert p['completed_positions']<=p['ordered']
        p['dispatch_s']=p['mixed_extra_s']+p['serial_s']
    return p
def collect(early):
    index=json.loads((P/'lock.json').read_bytes())
    rows=[];exits=[]
    for j,k in index['tasks']:
        f=f"{j['seed']}-{k}-20.gz"
        original=read(P/f)
        assert original['tag']==sha(P/'lock.json')
        con=None
        if not early:
            rec=read(PANEL/f)
            assert rec['source']==sha(P/f) and rec['code']==sha(R/'switch.py')
            con=rec['counts']
            for a,y in rec['off'].items():
                orig=original['rows'][a[4:]]
                assert y['row']['timing']==orig['row']['timing'] and y['mask'].keys()==orig['mask'].keys()
                assert y['seal'].get('mixed_us',0)==0 and con[a].get('mix_ack',0)==0
                rows.append(detailed(k,arms[a[4:]]+'-off',y,con[a],exits))
        for a,label in arms.items():
            rows.append(detailed(k,label,original['rows'][a],None if con is None else con.get(a),exits))
    save(pd.DataFrame(exits),'per_exit')
    d=pd.DataFrame(rows)
    a=pd.read_csv(LIVE/'results/annotated.csv')
    subset=a[(a.status=='missing')&(a.at_loss=='paid_absent')&(a.taken_over==0)&(a.have_prior==1)]
    assert (subset.boundary_ack>=128).all()
    cols=['policy','k','seed']
    w=subset.groupby(cols).size().rename('released').reset_index()
    d=d.merge(w,on=cols,how='left',validate='1:1')
    d.loc[d.policy.isin(S),'released']=d.loc[d.policy.isin(S),'released'].fillna(0)
    g=subset.groupby(cols[:2]).agg(released=('session','size'),live=('old_live','sum'),space=('space','sum'),time=('timing','sum'),storage=('pin_fit','sum'))
    h=a.groupby(cols[:2]+['status']).size().unstack()
    assert g.released.tolist()==[23,240,27,212]
    save(h.join(g).reset_index(),'failure_chain')
    for t in d[d.policy.isin(S)].itertuples():
        p=a[(a.policy==t.policy)&(a.k==t.k)&(a.seed==t.seed)]
        assert len(p)==t.gen and (p.status=='timely').sum()==t.gen_ok
    return save(d,'days')
def measures(x):
    y=dict(G=100*x.gen_ok/x.gen,T=100*x.onsite/x.exposed_exits,B10000=10000*x.unique_late/x.N,
       A=x.A,D=x.D,A_drain=x.A_drain,Arate=100*x.A/x.N,release_pct=100*x.released/x.gen,
       ready_pct=100*x.ready/x.gen,promoted_pct=100*x.promoted/x.gen,paid_s=x.gpu_us*1.e-6/x.N,
       MB=x.id_bytes*1.e-6/x.N)
    if 'dispatch_s' in x:
        y.update(dispatched_per_session=x.dispatch_s/x.N,completed=x.completed_positions/x.N,added_s=x.stream_s/x.N,
            useful_pct=100*x.useful/x.seen)
    return y
def analyze(d,early):
    keys=['k','policy']
    keep=[f for f in d if f not in keys+['site','day','seed','mean_mem','wait99']]
    agg=d.groupby(keys)[keep].sum(min_count=1)
    totals=agg.assign(**measures(agg))
    totals['mem']=d.groupby(keys).mean_mem.mean()
    totals['median_p99']=d.groupby(keys).wait99.median()
    save(totals.reset_index(),'summary')
    assert totals.xs('Standalone',level=1).unique_late.tolist()==[226,629]
    assert totals.xs('Joint',level=1).unique_late.tolist()==[110,505]
    assert totals.xs('Load',level=1).unique_late.tolist()==[132,499]
    ds=sorted(d.day.unique());n=len(ds);assert n==37
    ix=np.random.default_rng(92704).integers(n,size=(30000,n))
    w=np.zeros((len(ix)+1,n))
    np.add.at(w,(np.arange(len(ix))[:,None],ix),1)
    w[-1]=1
    obs={};cis=[];robust=[]
    for (k,a),sub in d.groupby(keys):
        day=sub.groupby('day')[keep].sum(min_count=1).reindex(ds,fill_value=0)
        obs[k,a]=measures(pd.DataFrame(w@day.to_numpy(),columns=keep))
    def contrast(k,a,k0,b):
        for name,s in obs[k,a].items():
            values=(s-obs[k0,b][name]).to_numpy()
            if np.isnan(values[-1]):continue
            assert np.isfinite(values).all()
            lo,hi=np.quantile(values[:-1],[.005,.995])
            cis.append(dict(k=k,policy=a,base_k=k0,base=b,metric=name,diff=values[-1],lo99=lo,hi99=hi))
    for a in S:
        contrast(8,a,4,a)
        for k in (4,8):
            for b in ['Standalone',a[0]+'-g']+([] if early else [a+'-off']):
                contrast(k,a,k,b)
                for typ,units in [('site',sorted(d.site.unique())),('omit_day',ds)]:
                    for unit in units:
                        t=d[(d.k==k)&((d.site==unit) if typ=='site' else (d.day!=unit))]
                        h=t.groupby('policy')[keep].sum(min_count=1)
                        assert h.loc[a,'N']==h.loc[b,'N']
                        v=measures(h)
                        robust.append(dict(k=k,policy=a,base=b,check=typ,unit=unit,
                              G=v['G'][a]-v['G'][b],Bdiff=h.loc[a,'unique_late']-h.loc[b,'unique_late'],
                              A=h.loc[a,'A']-h.loc[b,'A'],drain=h.loc[a,'A_drain']-h.loc[b,'A_drain']))
    c=save(pd.DataFrame(cis),'intervals')
    save(pd.DataFrame(robust),'sensitivity')
    print(c.query("(metric=='release_pct' and k!=base_k) or (metric=='B10000' and base=='Standalone') or (base.str.contains('off') and metric in ['G','A','A_drain','B10000'])",engine='python').round(3).to_string(index=False))
    rows=[]
    for a in S:
        z=totals.xs(a,level=1)
        inc=z.loc[8,'release_pct']-z.loc[4,'release_pct'];drop=z.loc[4,'G']-z.loc[8,'G']
        rows.append(dict(policy=a,increase_pp=inc,loss_G_pp=drop,descriptive_pct=100*inc/drop))
    save(pd.DataFrame(rows),'decomposition')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--frozen-only',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--panel',type=Path,default=R/'panel')
    opt=p.parse_args()
    OUT=opt.out;OUT.mkdir(exist_ok=True,parents=True)
    PANEL=opt.panel
    calibration()
    analyze(collect(opt.frozen_only),opt.frozen_only)
