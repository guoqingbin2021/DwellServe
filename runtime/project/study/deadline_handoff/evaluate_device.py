from device_plan import *
import pandas as pd,numpy as np
def export(v,name):
    f=pd.DataFrame(v);f.to_csv(P/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.11g')
    return f
def hardware():
    assert sha(P/'device.json')=='12427ee832c5666731f48de4c2ee55eb03afb82d980522490f3b066f9b353594'
    conf=spec()
    assert conf==json.loads((P/'device.json').read_bytes())
    old=json.loads((P/'restart.json').read_bytes())
    assert len(old)==10 and all(sha(P/q)==v for q,v in old.items())
    out=[]
    for card in conf['cards']:
        for case in conf['cases']:
            i=case['i'];path=P/'devices'/str(card)/(str(i)+'.json')
            doc=json.loads(path.read_bytes())
            assert (doc['card'],doc['idx'])==(card,i)
            data=doc['trial']
            assert [v['arm']for v in data]==case['order'][card:]+case['order'][:card]
            ref=next(v for v in data if v['arm']=='share')
            assert len(ref['kv'])==36 and len(ref['foreground'])==9
            for order,t in enumerate(data):
                opt=case['plans'][t['arm']]
                n=min(len(t['peer_tokens']),len(ref['peer_tokens']))
                assert n>=3 and t['same_peer']==(t['peer_tokens'][:n]==ref['peer_tokens'][:n])
                assert t['same_kv']==(t['kv']==ref['kv'])and t['same_head']==(t['foreground']==ref['foreground'])
                assert (t['pause']>0)==bool(opt) and t['elapsed']>0 and t['max_gap']>=t['pause']-1.e-6
                incoming=t['elapsed']<=case['slack'];peer=t['pause']<=case['available']
                assert t['joint']==(incoming and peer)
                out.append(dict(card=card,case=i,seed=case['seed'],sid=case['sid'],turn=case['k'],arm=t['arm'],order=order,
                    pre_restart=str(path.relative_to(P))in old,act=int(bool(opt)),planned=int(bool(case['plans']['min'])),
                    both_actions=int(bool(case['plans']['whole'])),elapsed=t['elapsed'],wait=t['wait'],pause=t['pause'],
                    predicted=opt['finish'] if opt else sum(y for x,y in case['costs']),debit=opt['debit']if opt else 0,
                    max_gap=t['max_gap'],progress=t['progress'],joint=int(t['joint']),incoming=int(incoming),peer_late=int(not peer),
                    strictgap=int(incoming and t['max_gap']<=case['available']),peer_len=n,peer_equal=int(t['same_peer']),
                    tokens_equal=int(t['same_head']),layers_equal=int(t['same_kv']),peak=t['peak']))
    rows=export(out,'a40_pairs');summary=[]
    for tag,mask in [('all',rows.card>=0),('min_feasible',rows.planned==1),('whole_feasible',rows.both_actions==1)]:
        u=rows[mask]
        for card,g in [('all',u)]+list(u.groupby('card')):
            for arm,v in g.groupby('arm'):
                summary.append(dict(subset=tag,card=card,arm=arm,N=len(v),**{k:v[k].sum()for k in ['act','joint','incoming','strictgap','peer_late','peer_equal','tokens_equal','layers_equal']},
                    median_ttft_ms=v.elapsed.median()*1000,median_gap_ms=v.max_gap.median()*1000,mean_debit_ms=v.pause.mean()*1000,
                    median_progress=v.progress.median(),peak_GiB=v.peak.max()/2**30))
    df=export(summary,'a40_summary')
    print(df[df.card=='all'][['subset','arm','N','act','joint','incoming','peer_late','strictgap','median_ttft_ms','mean_debit_ms','median_gap_ms','layers_equal']].round(2).to_string(index=False))
    paired=[]
    # Cluster all three cards and all cases from the same parent trace together.
    for tag,v in [('all',rows),('min_feasible',rows[rows.planned>0]),('whole_feasible',rows[rows.both_actions>0])]:
        index=['seed','case','card']
        tab=v.pivot(index=index,columns='arm',values=['joint','pause','elapsed','strictgap','max_gap'])
        w=pd.get_dummies(tab.index.get_level_values('seed'),dtype=float).values.T
        n=w.sum(axis=1)
        z=np.random.default_rng(66630).multinomial(len(n),[1./len(n)]*len(n),size=30000)
        for ref in ['share','whole','suffix']:
            for k in ['joint','pause','elapsed','strictgap','max_gap']:
                diff=(tab[k,'min']-tab[k,ref]).to_numpy()
                x=w@diff
                lo,hi=np.quantile((z@x)/(z@n),[.025,.975])
                paired.append(dict(subset=tag,vs=ref,metric=k,n=len(tab),seeds=len(n),mean_delta=diff.mean(),pointwise_low=lo,pointwise_high=hi,positive=(diff>0).sum(),negative=(diff<0).sum()))
    export(paired,'a40_differences')
if __name__=='__main__':hardware()

