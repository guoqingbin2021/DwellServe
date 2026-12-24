"""Audit recorded controller rounds without importing the GPU runtime."""
from post import *
from timing import sha,load
def summary(out,dry=False):
    rows=[];losses=[];actors=[];actions=[];placements={};decs={}
    if not dry:
        lock=load(Q/'hardware/schedule.json')
        assert lock['plan']==sha(Q/'controller_plan.json')
        for n,h in lock['source'].items():assert sha(Q/n)==h
    refs=[load(Q/f'reference/{i}.json') for i in range(5)]
    for real in ([False]if dry else [False,True]):
        for idx in range(24):
            d=read(Q/('hardware'if real else 'dry01')/f'{idx:02d}.gz')
            j=d['job'];events=d['events'];f=d['cut'];lost=d['loss'];loc=d['initial'];a=j['arm'];clients=j['clients']
            assert d['device']==real and f>=5 and d['kill']['exitcode']!=0 and len(loc)==clients
            assert all(h in range(3)for h in loc.values()) and all(x[2]==j['failed']for x in d['exposed'])
            if real:
                assert j==lock['jobs'][idx] and len(d['hardware'])==3
                assert all('A40'in v['name'] for v in d['hardware'].values())
            assert set(lost)=={str(x[0])for x in d['exposed']if x[1]=='gen'}
            decisions=[e[2:6] for e in events if e[1]=='offer'and e[7]]
            if not real:placements[idx]=loc;decs[idx]=decisions
            assert sum(e[6]for e in events if e[1]=='offer')==d['pledge']<=3068456*clients
            assert d['bytes']<=96561068*clients
            primary=loc==placements[idx];same=decs[idx]==decisions
            meta=dict(run=idx,arm=a,case=j['case'],failed=j['failed'],clients=clients,device=int(real))
            for e in events:
                phase='setup' if e[0]==0 else 'live'
                actions.append(dict(meta,phase=phase,clock_s=e[0]-d['setup'],event=e[1],session=e[2],worker=e[3],
                    positions=e[4],mode=e[5]if e[1]=='offer'else None,charge_us=e[6]if e[1]=='offer'else None,
                    accepted=int(e[7])if e[1]=='offer'else None,pool_reserved=e[8]if e[1]=='offer'else None))
            actions.append(dict(meta,phase='live',clock_s=f,event='terminate',worker=j['failed']))
            actions.append(dict(meta,phase='live',clock_s=f+d['kill']['detection'],event='detected',worker=j['failed']))
            n=ok=hit=route=prepared=token=on=0
            intervals=[];stamps=d['stamps'];lengths=[];matched=original=0
            for i,t in stamps.items():
                pre=[u for u in t if u<=f]
                assert all(s<v for s,v in zip(t,t[1:]))
                token+=len(pre)
                intervals.extend(np.diff(pre)*1000)
                if real:
                    c=d['correct'][i];seq=c['tokens']
                    assert len(seq)==len(t)
                    eq=seq==refs[int(i)]['output'][:len(seq)]
                    assert eq==c['same']
                    original+=int(c['original']and c['history'])
                    matched+=int(eq and c['history'])
                actors.append(dict(meta,session=i,primary=loc[i],tokens_pre=len(pre),ttft=pre[0]if pre else None,
                    prompt_ok=c['history']if real else None,all_ok=c['same']if real else None,setup_ttft=d['setup_times'][i][0]))
            for i,x in lost.items():
                n+=1
                assert x['n']==sum(t<=f for t in stamps[i]) and x['ttft']==stamps[i][0] and x['post']==len(stamps[i])-x['n']
                rr=x.get('route');tt=x['pause']
                assert (tt is None)==(x['post']==0)
                if tt is not None:
                    assert abs(x['ttft']+stamps[i][x['n']]-f-tt)<1e-7
                match=x['post']>=8
                if real:
                    c=d['correct'][i];match=match and c['history']and c['original']and c['match8']
                met=bool(match and tt is not None and tt<=1)
                ok+=int(match);hit+=int(met);route+=int(rr is not None);on+=int(x['post']>0)
                prepared+=int(x['ack']>=128)
                reason='timely' if met else ('no_route' if not rr else 'no_output' if tt is None else 'unverified' if not match else 'ttft' if x['ttft']>1 else 'restart')
                losses.append(dict(meta,session=i,classification=reason,ctx=x['ctx'],n=x['n'],receiver=x['dest'],ack=x['ack'],ttft=x['ttft'],
                    routed=bool(rr),dest=rr[0]if rr else None,kind=rr[1]if rr else None,actual=rr[2]if rr else 0,start=rr[3]if rr else None,
                    pause=tt,exit_to_token=tt-x['ttft']if tt is not None else None,post=x['post'],state=x['end_state'],timely=int(met),
                    verified=match if real else None))
            ack=mixed=moves=peak=0;work=integral=elapsed=0.
            for start,end,cmd in d['rounds']:
                assert start<end
                assert len(cmd)==(3 if start<f else 2)
                for h,layout,active,q,r in cmd:
                    assert sum(layout.values())<=26000
                    if real:
                        moves+=r['moved'];peak=max(peak,r['peak'])
                        if q:assert r['ack']==q['end']
                    if q:
                        actions.append(dict(meta,phase='live',clock_s=end,event='complete_'+q['kind'],session=q['sid'],worker=h,
                            positions=q['end'],from_position=q['start'],replayed_from=q['actual'],worker_s=r['time'],
                            mixed=int(q['mix']),held=sum(layout.values()),round_start=start,active=len(active)))
                    if q and q['kind']=='sb':
                        assert end<=f and not (q['mix']and a.endswith('-off'))
                        ack+=q['end']-q['start']
                        if q['mix']:mixed+=q['end']-q['start']
                        work+=r['time']
                elapsed+=end-start
                integral+=max(cmd_i[4]['time']for cmd_i in cmd)
            rows.append(dict(meta,setup_s=d['setup'],cut_s=f,detection_s=d['kill']['detection'],request_s=d['kill'].get('request'),
                primaries_same=primary,offers_same=same,offers=len(decisions),releases=sum(e[1]=='release'for e in events),
                charged_s=d['pledge']/1e6,wire_accounted=d['bytes'],tokens_sent=sum(t[3]for t in d['transfers']),
                sb_completed=ack,mixed=mixed,ack_at_loss=sum(x['ack']for x in lost.values()),peak_mass=max([0]+[u[3]for u in d['ticks']]),
                scheduler_s=sum(u[1]for u in d['ticks']),steps=len(d['rounds']),worker_with_work_s=work,critical_worker_s=integral,round_s=elapsed,
                peak_bytes=peak if real else None,positions_moved=moves if real else None,
                pre_steps=token,pre_tokens_s=token/f,gaps=len(intervals),p50=np.median(intervals),p95=np.percentile(intervals,95),
                p99=np.percentile(intervals,99),maximum=max(intervals),over100=np.mean(np.array(intervals)>100),
                losses=n,prepared=prepared,routed=route,resumed=on,eight=ok,timely=hit,matched_all=matched if real else None,original_ok=original if real else None))
    v=pd.DataFrame(rows)
    assert not v.duplicated(['case','arm','device']).any()
    csv(pd.DataFrame(actions).sort_values(['device','run','clock_s'],kind='stable'),out/'controller_actions.csv')
    csv(v,out/'controller.csv')
    csv(pd.DataFrame(losses),out/'controller_losses.csv')
    csv(pd.DataFrame(actors),out/'controller_clients.csv')
    print(v.groupby(['device','arm'])[['losses','prepared','routed','resumed','eight','timely','sb_completed','mixed','releases','primaries_same','offers_same','matched_all']].sum().to_string())
    print(v.groupby(['device','arm'])[['p99','pre_tokens_s','detection_s','charged_s','scheduler_s']].median().round(4).to_string())
if __name__=='__main__':
    folder=Q/sys.argv[1];folder.mkdir(exist_ok=True,parents=True)
    summary(folder,'dry'in sys.argv)
