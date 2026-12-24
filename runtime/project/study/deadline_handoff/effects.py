from load_pressure import *
import numpy as np,pandas as pd
from evaluate_device import export

def rows():
    data=[];exits=[];unpaired=[]
    for t in lock()['tasks']:
        j=t['j'];seed=j['seed']
        group=t['tag']if t['tag']=='historical'else j['domain']
        base=None
        for arm in t['arms']+(['bound_share']if group!='historical'else []):
            old=group!='historical'and arm=='bound_share'
            z=read(P/('replay'if old else'bridge')/(str(seed)+'-'+('prior_share'if old else arm)+'.json.gz'))
            assert z['seed']==seed and z['digest']==t['digest']
            if base is None:base=z
            check(z,base)
            meta=dict(group=group,seed=seed,arm=arm,site=j['site'],day=j['day'])
            assert z['N']==base['N'] and set(z['sets']['A'])==set(z['sets']['U'])|set(z['sets']['D'])
            assert len(set(z['sets']['D'])-set(z['sets']['U']))==z['F']
            active=[]
            for e in z['exits_detail']:
                n=len(e['loss']);ok=sum(a['within'] for a in e['loss']);ready=sum(a['ready']<=1 for a in e['loss'])
                assert all(a['within']==(a['ttft']+a['stall']<=1) and a['ready']>=a['hold'] for a in e['loss'])
                active.append(dict(**meta,host=e['host'],time=e['t'],impacted=n,ok=ok,ready=ready,
                    ontime=ok/n if n else None,ready_rate=ready/n if n else None,promoted=sum(a['promoted'] for a in e['loss'])))
            exits.extend(active)
            assert len(active)==z['exits'] and sum(a['ok']for a in active)==z['within']
            assert abs(sum(x['ontime']or 0 for x in active)-z['onsite'])<1e-6
            for x in z['pauses']:
                assert x['pause']+x['step']<=x['limit']+1.e-6
                unpaired.append(dict(**meta,**x))
            keys=['N','D','A','U','F','E','D_not_pre_late','loss','exits','within','onsite','ready1','exposed_exits',
              'promoted','peak','mean_mem','ttft_p99','wait_p99','H','R','total_work_h','charged_network_gb','seconds',
              'lost_during','place_hash','plan_hash','digest','timing_digest','calls']
            info={k:z[k]for k in keys}
            info.update(**meta,cohost=z['counts'].get('cohost',0),pauses=sum(x['pause']>0 for x in z['pauses']),gpu_h=z['R']+z['total_work_h'],
                sumready=sum(a['ready_rate']or 0 for a in active),max_pause=max([a['pause']for a in z['pauses']]+[0]))
            data.append(info)
    df=export(data,'bridge_jobs')
    export(exits,'bridge_exits');export(unpaired,'bridge_actions')
    assert len(df)==1392
    sums=[]
    for (group,arm),m in df.groupby(['group','arm']):
        for site,t in [('all',m)]+list(m.groupby('site')):
            info={k:t[k].sum()for k in ['N','D','A','F','U','E','D_not_pre_late','calls','pauses','seconds','lost_during','loss','within','ready1','exits','exposed_exits','cohost','promoted','gpu_h','charged_network_gb']}
            sums.append(dict(group=group,arm=arm,site=site,**info,jobs=len(t),days=t.day.nunique(),exit_ok=t.onsite.sum()/t.exposed_exits.sum()*100,
                exit_ready=t.sumready.sum()/t.exposed_exits.sum()*100,mem=t.mean_mem.mean(),peak=t.peak.max(),max_pause=t.max_pause.max(),
                ttft_p99=t.ttft_p99.median()*1000))
    return df,export(sums,'bridge_summary')
def family(meta,x,denom,w):
    center=x.sum(axis=0)*10000/denom.sum()
    rep=w@x*10000/(w@denom)[:,None]
    std=rep.std(axis=0,ddof=1)
    live=std>1.e-9
    crit=np.quantile(np.max(np.abs((rep[:,live]-center[live])/std[live]),axis=1),.95)if live.any()else 0
    for i,t in enumerate(meta):
        lo=center[i]-crit*std[i];hi=center[i]+crit*std[i]
        t.update(clusters=len(denom),total=x[:,i].sum(),per10k=center[i],low=lo,high=hi,critical=crit,
            sign=('lower'if hi<0 else'higher'if lo>0 else'uncertain')if live[i]else'degenerate')
    return meta
def infer(df):
    allrows=[]
    for tag,t in df.groupby('group'):
        terms=[(a+'_safe',a+'_share',None,None)for a in (levels if tag=='historical'else ['bound'])]
        if tag=='historical':
            for a,b in [('risk','load'),('bound','load'),('bound','spread'),('bound','risk')]:
                for l in ['_share','_safe']:terms.append((a+l,b+l,None,None))
                terms.append((a+'_safe',b+'_safe',a+'_share',b+'_share'))
        for block in ([1,7] if tag=='historical' else [1]):
            dates=t.groupby('seed').day.first().sort_index()
            if block==7:
                d=pd.to_datetime(dates);dates=(d-d.min()).dt.days//7
            wt=pd.get_dummies(dates,dtype=float).values.T
            v=t.pivot(index='seed',columns='arm',values=['N','A','D','F','U','D_not_pre_late','gpu_h','charged_network_gb','E']).sort_index()
            assert not v.isna().any().any() and v.N.nunique(axis=1).max()==1
            den=wt@v.N.iloc[:,0].to_numpy()
            w=np.random.default_rng(513681).multinomial(len(den),[1/len(den)]*len(den),30000)
            for name,measures in [('main',['A','D']),('secondary',['U','F','E','D_not_pre_late','gpu_h','charged_network_gb'])]:
                cols=[];meta=[]
                for a,b,c,d0 in terms:
                    for k in measures:
                        change=v[k,a]-v[k,b]
                        if c:change=change-v[k,c]+v[k,d0]
                        cols.append(wt@change.to_numpy())
                        meta.append(dict(group=tag,block=block,family=name,method=a,reference=b,interaction=bool(c),measure=k))
                allrows.extend(family(meta,np.stack(cols,axis=1),den,w))
    return export(allrows,'bridge_intervals')
if __name__=='__main__':
    f,s=rows()
    r=infer(f)
    print(s[(s.site=='all')][['group','arm','N','D','A','F','U','pauses','lost_during','exit_ok','gpu_h']].round(2).to_string(index=False))
    print(r[(r.family=='main')&(r.group=='historical')&(r.block==1)][['method','reference','interaction','measure','total','low','high']].round(2).to_string(index=False))

