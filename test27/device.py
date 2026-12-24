"""Recompute post-freeze GPU observations from stored events without GPU access."""
from pathlib import Path
import csv,sys,json,hashlib,collections,argparse,random
import numpy as np,pandas as pd
Q=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(f):return json.loads(f.read_bytes())
def save(d,n):
    d.to_csv(OUT/(n+'.csv'),index=False,lineterminator='\n',float_format='%.12g')
    return d
def hardware(host,strict):
    folder=Q/host
    info=load(folder/'record.json')
    assert info['net']==sha(Q/'net.py')
    for k,v in info['engine'].items():assert sha(Q/'engine'/k)==v
    assert info['loopback']==(host=='a40') and host.upper() in info['device']['gpu']
    roster=load(folder/'roster.json')
    assert len(roster)==54
    rows=[];allruns={}
    for j in roster:
        f=folder/('%02d-%s.json'%(j['id'],j['mode']))
        if not f.exists() and not strict:continue
        z=load(f);v=z['receiver']
        assert z['job']==j and z['exitcode']!=0 and v['admitted'] and v['end']==j['ctx']+j['n']
        ok=z['expected']==v['continuation'] and z['committed_ok']
        assert len(v['continuation'])==8 and z['correct']==ok
        assert z['issue']<=z['times'][0][1]<=z['cut']<=z['requested']<=z['detected']<=z['sent']<=z['arrival']
        assert abs(z['pause_s']-(z['times'][0][1]-z['issue']+z['arrival']-z['cut']))<2.e-7
        assert z['confirmed']==v['prefix']==(z['ack'][-1][0]if z['ack']else 0)
        assert v['at_cut']==z['confirmed']//128*128 and all(a[1]<=z['cut']for a in z['ack'])
        assert v['at_cut']<=v['processed']<=v['goal']<=v['end']
        assert all(top<=j['ctx']+n for top,_,_,_,n in z['offers'])
        if j['mode']=='cold':assert not v['goal'] and not z['offers']
        assert sum(t[1]-t[0]for t in v['segments'])==v['end']-v['at_cut']
        # The interval ends at receiver-side arrival. No cross-machine clock subtraction.
        ts=np.asarray(v['stamps'][1:]);first=np.asarray(v['first'])
        assert ts.size==len(v['modes'])==len(v['live'])-1
        assert ts[-1]>v['arrived'] and len(first)==j['b']
        row=dict(device=host,shape=j['id'],mode=j['mode'],b=j['b'],ctx=j['ctx'],n=j['n'],x=j['x'],tick=j['tick'],order=len(rows),
            correct=int(ok),on_time=int(ok and z['pause_s']<=1),ttft=z['ttft'],pause=z['pause_s'],cut_s=z['cut_s'],
            detected=z['detected']-z['cut'],confirmed=z['confirmed'],usable=v['at_cut'],processed=v['processed'],goal=v['goal'],
            network_pre=sum(z['pre_bytes']),network_post=sum(z['post_bytes']),reserved=v['peak_reserved'],
            suffix=v['end']-v['at_cut'],computation=v['segments'][-1][3]-v['loaded'],load_s=v['loaded']-v['arrived'])
        # Compare local durations only. The residual includes receiver polling and both message paths.
        row['residual_s']=row['cut_s']-row['detected']-row['load_s']-row['computation']
        row['margin_s']=1-row['pause']
        row['covered']=int(row['usable']>=row['ctx'])
        row['pre_steps']=int((ts<=v['arrived']).sum())
        assert row['residual_s']>=-1e-5 and abs(row['ttft']+row['cut_s']-row['pause'])<2e-7
        for phase,stop in [('pre',v['arrived']),('all',ts[-1])]:
            t=ts[ts<=stop]
            if not len(t):
                for metric in ['steps_s','TPOT','p50','p95','p99']:row[phase+'_'+metric]=np.nan
                continue
            gaps=np.concatenate([np.diff(np.r_[s,t])for s in first])*1000
            assert gaps.min()>0
            row[phase+'_steps_s']=len(t)/(stop-v['initial'])
            row[phase+'_TPOT']=gaps.mean()
            for q in (50,95,99):row[phase+'_p'+str(q)]=np.percentile(gaps,q)
        allruns[j['id'],j['mode']]=z
        rows.append(row)
    d=save(pd.DataFrame(rows),host+'_episodes')
    pairs=[]
    for shape,sub in d.groupby('shape'):
        if len(sub)!=3:assert not strict;continue
        keys=('cold','serial','mixed')
        rec=[allruns[shape,k]for k in keys];s=sub.set_index('mode')
        z=min(len(v['receiver']['live'])for v in rec)
        fg=[v['receiver']['live'][:z]for v in rec]
        pairs.append(dict(device=host,shape=shape,fg_len=z,fg_match=int(fg[0]==fg[1]==fg[2]),
            same_history=int(len({v['primary_digest']for v in rec})==1),same_input=int(len({v['given']for v in rec})==1)))
    check=save(pd.DataFrame(pairs),host+'_history')
    if strict:assert len(check)==18 and check.same_input.sum()==18
    summ=d.groupby('mode').median(numeric_only=True)
    for c in ('correct','on_time'):summ[c]=d.groupby('mode')[c].sum()
    summ['n_cases']=d.groupby('mode').size()
    save(summ.reset_index(),host+'_summary')
    print(host,summ[['n_cases','correct','on_time','pause','cut_s','detected','pre_steps_s','pre_p99','all_p99']].round(3).to_string())
    if len(pairs):print(check[['fg_match','same_history','same_input']].sum().to_dict())
    if not strict:return
    save(d.groupby(['n','mode'],as_index=False).agg(count=('shape','size'),timely=('on_time','sum'),matches=('correct','sum'),
        prefix=('usable','median'),full_input=('covered','sum'),pause=('pause','median'),
        steps=('pre_steps_s','median'),p99=('pre_p99','median'),margin=('margin_s','median')),host+'_age')
    rng=np.random.default_rng(92704);ix=rng.integers(18,size=(30000,18));rows=[]
    for a,b in [('mixed','serial'),('mixed','cold'),('serial','cold')]:
        p=d[d['mode']==a].set_index('shape').sort_index()
        q=d[d['mode']==b].set_index('shape').sort_index()
        assert list(p.index)==list(q.index)==list(range(18))
        for c in ['on_time','pause','cut_s','pre_steps_s','pre_TPOT','pre_p99','all_p99','usable','processed']:
            gap=(p[c]-q[c]).to_numpy()
            mult=100 if c=='on_time'else 1
            lo,hi=np.quantile(np.nanmean(gap[ix],axis=1)*mult,[.025,.975])
            rows.append(dict(device=host,a=a,b=b,metric=c,mean_change=np.nanmean(gap)*mult,lo=lo,hi=hi,higher=sum(gap>0),lower=sum(gap<0),equal=sum(gap==0),observed=np.isfinite(gap).sum()))
    save(pd.DataFrame(rows),host+'_paired')
def matched_inputs():
    # Verify the design without imposing any equality on outcomes.
    import itertools
    a,b=[Q/u for u in ('a40','a10')]
    roster=load(a/'roster.json')
    assert roster==load(b/'roster.json') and len(roster)==54
    orders=collections.Counter(tuple(j['mode'] for j in roster[k:k+3]) for k in range(0,54,3))
    assert orders=={order:3 for order in itertools.permutations(['serial','cold','mixed'])}
    out=[]
    for j in roster:
        fn='%02d-%s.json'%(j['id'],j['mode'])
        x,y=[load(root/fn) for root in (a,b)]
        out.append(dict(shape=j['id'],mode=j['mode'],same_input=int(x['given']==y['given']),
            same_history=int(x['primary_digest']==y['primary_digest']),same_reference=int(x['expected']==y['expected'])))
    frames=save(pd.DataFrame(out),'host_inputs')
    print('Matched inputs across platforms',frames[['same_input','same_history','same_reference']].sum().to_dict())
def replay_fits(strict):
    root=Q/'snapshots';rec=load(root/'metadata.json')
    assert sha(Q/'prior.csv')==rec['source'] and sha(Q/'witness.py')==rec['code']
    h=Q.parent;src=(h/'experiment'if(h/'experiment').exists()else h)/'live27/results/annotated.csv'
    with src.open(encoding='utf8')as f:
        jobs=[r for r in csv.DictReader(f)if r['k']=='8' and r['at_loss']=='paid_absent'and r['status']=='missing'and r['taken_over']=='0' and r['have_prior']=='1'and r['old_live']=='1']
    with (Q/'prior.csv').open(encoding='utf8')as f:assert jobs==list(csv.DictReader(f))
    random.Random(124927).shuffle(jobs)
    rows=[]
    for i,j in enumerate(jobs):
        fp=root/f'{i:03d}.json'
        if not fp.exists()and not strict:continue
        d=load(fp);assert d['job']==j
        a=bool(d['admit']);slack=float(j['slack'])
        assert a==(j['space']=='1')==(float(j['slot_free'])>=float(j['claim']))
        t=float(j['optimistic_service'])
        row=dict(idx=i,policy=j['policy'],seed=j['seed'],session=j['session'],turn=j['call'],streams=int(float(j['active_streams'])),
           context=j['context'],age=j['age'],boundary=int(float(j['boundary_ack'])),remaining=int(float(j['remaining'])),
           admits=int(a),slack=slack,estimate=t,estimated_pass=int(j['timing']),holdable=int(j['storage']))
        if a:
            assert len(d['cold']['next8'])==len(d['retained']['next8'])==8
            good=d['cold']['next8']==d['retained']['next8']
            assert d['match']==good
            u=d['retained']['service'];c=d['cold']['service']
            hit=good and u<=slack
            assert int(t<=slack)==row['estimated_pass']
            row.update(match=int(good),fg_match=int(d['fg_match']),shared=d['shared'],observed=u,cold=c,
                pass_retained=int(hit),pass_cold=int(c<=slack),steady=int(hit and row['holdable']),
                abs_delta=abs(t-u),abs_pct=100*abs(t-u)/u,agreement=int(bool(row['estimated_pass'])==hit))
        rows.append(row)
    r=save(pd.DataFrame(rows),'snapshots')
    g=r.groupby('policy')
    s=g[['admits','estimated_pass','holdable','match','fg_match','pass_retained','pass_cold','steady','agreement']].sum()
    s['all']=g.size();s['median_abs']=g.abs_delta.median();s['median_ape']=g.abs_pct.median()
    print(save(s.reset_index(),'service_summary').round(4).to_string(index=False))
    if strict:assert len(r)==442 and s.admits.tolist()==[99,91] and s.estimated_pass.tolist()==[60,48]
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',required=True,type=Path);cli.add_argument('--partial',action='store_true')
    args=cli.parse_args();OUT=args.out;OUT.mkdir(parents=True,exist_ok=True)
    for host in ['a40','a10']:
        if (Q/host/'record.json').exists()or not args.partial:hardware(host,not args.partial)
    if not args.partial:matched_inputs()
    replay_fits(not args.partial)
