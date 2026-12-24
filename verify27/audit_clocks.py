"""Post hoc replay of the captured round boundaries and decisions, without device access."""
from traceback27 import *
from retry import fixed
import tempfile
def packed(x):return json.dumps(x,separators=(',',':'))
def byid(d,i):
    return [(round(v[0]-d['setup'],6),v[3],v[4],v[5])for v in d['events'] if v[1]=='offer'and v[2]==i and v[7]]
def pair(meta,m,a):
    x,y=m.d,a.d
    left=offers(x);right=offers(y)
    first=next((k for k,(u,v) in enumerate(zip(left,right),1)if u!=v),0 if len(left)==len(right)else min(len(left),len(right))+1)
    u,v=m.ticks[0],a.ticks[0]
    # Direct substitution of the peer's first-token waits at the first decision only.
    v2=Trace(y,slacks=times(x)).run().probes
    u2=Trace(x,slacks=times(y)).run().probes
    for z in (m,a):
        for i,w in enumerate(z.ticks[0][0]):assert abs(w[1]-times(z.d)[i])<1e-7
    out=dict(meta,main_same=x['initial']==y['initial'],same=left==right,unordered_same=sorted(left)==sorted(right),
         same_targets={t[0]for t in left}=={t[0]for t in right},common_receivers_equal=all(h==g for j,h,_,_ in left for k,g,_,_ in right if j==k),
         first_difference=first,model=packed(left),observed=packed(right),first_model=packed(u[1]),first_device=packed(v[1]),
         modeled_first=left[0][2],observed_first=right[0][2],first_only_depth=left[0][:2]==right[0][:2]and left[0][3]==right[0][3]and left[0][2]!=right[0][2],
         model_waits_in_device=packed(v2),device_waits_in_model=packed(u2),same_model_first=v2==u[1],same_device_first=u2==v[1],
         same_model_depth=v2[0]==u[1][0],same_device_depth=u2[0]==v[1][0])
    for b,z in [('model_',m),('device_',a)]:
        d=z.d
        st=d['rounds'][0]
        wt=max(t[4]['time']for t in st[2])
        assert st[0]>=0 and st[1]-st[0]>=wt-1e-7
        vals=dict(setup=d['setup'],tick=d['ticks'][0][0],tick_n=z.ticks[0][0][0][3],k20=z.ticks[0][0][0][4],
            first_s=times(d)[0],first_begin=st[0],worker_max=wt,first_remainder=st[1]-st[0]-wt,cut_s=d['cut'],detection=d['kill']['detection'],
            work=sum(r[3]['end']-r[3]['start']for _,_,rows in d['rounds']for r in rows if r[3]and r[3]['kind']=='sb'),
            planned_billing=d['pledge']/1e6,charged_bytes=d['bytes'],n_rounds=len(d['rounds']),clock_origin=d['origin']-d['setup'])
        out.update({b+k:w for k,w in vals.items()})
    assert abs(out['model_clock_origin']-out['device_clock_origin'])<1e-6
    return out
def verify_record(z):
    d=z.d
    assert d['kill']['exitcode']!=0 and d['cut']>=5 and d['cut']<5.6
    if not d['device']:return
    assert len(d['hardware'])==3 and all('A40'in row['name']for row in d['hardware'].values())
    for i,c in d['correct'].items():
        g=load(Q/f'reference/{i}.json')['output']
        tokens=c['tokens'];assert len(tokens)==len(d['stamps'][i])and c['same']==(g[:len(tokens)]==tokens)
        if i in d['loss']:
            x=d['loss'][i];n=x['n']
            assert c['match8']==(len(tokens)>=n+8 and tokens[n:n+8]==g[n:n+8])
    assert all(sum(L.values())<=26000 and (q is None or u['ack']==q['end']) for _,_,rows in d['rounds'] for h,L,A,q,u in rows)
    assert max(t[3]for t in d['ticks'])<=15600 and d['pledge']<=3068456*d['job']['clients']
    assert d['bytes']<=96561068*d['job']['clients']
def report(z,i):
    d=z.d;t=d['loss'][str(i)];r=t.get('route')
    c=d['correct'].get(str(i))
    good=bool(c['match8']and c['history']and c['original'])if c else t['post']>=8
    tt=t['pause']
    if tt is not None:assert abs(t['ttft']+d['stamps'][str(i)][t['n']]-d['cut']-tt)<1.e-6
    success=int(good and tt is not None and tt<=1)
    a=z.removed.get(i,{})
    req=[v for v in z.requests if v['session']==i]
    cut=d['cut'];lag=d['kill']['detection']
    pre=[(e,hid,q['end'])for b,e,rows in d['rounds']if e<=cut for hid,la,ac,q,obs in rows if q and q['kind']=='sb'and q['sid']==i]
    assert t['ack']<=max([0]+[n for _,_,n in pre])
    if t['ack']:assert (t['dest'],t['ack'])in [w[1:]for w in pre]
    if r and t['post']:
        reason='timely'if success else 'token_check'if not good else 'first_and_notice'if t['ttft']+lag>=1 else 'late_restart'
    else:reason='queued' if ('rec',i) in z.endqueue else 'no_resume'
    return dict(session=i,ttft=t['ttft'],out_at_cut=t['n'],offers=packed(byid(d,i)),precut_copies=packed(pre),
        sb=t['dest'],ack=t['ack'],confirmed=int(t['ack']>=128),loss_ctx=t['ctx'],detected_s=lag,slack_at_notice=1-t['ttft']-lag,
        before=packed(z.before),incoming=packed(z.incoming),queue_order=packed(z.order),matching=packed(z.matches),
        release=packed(a),release_at_s=a.get('when'),evictable_free=a.get('available'),required=a.get('need'),
        cold_calls=z.tries[i],retry=z.retry[i],cold_requests=packed(req),waiting_end=int(('rec',i)in z.endqueue),
        destination=r[0]if r else None,kind=r[1]if r else '',retained=r[2]if r else 0,
        route_delay=r[3]if r else None,post_send_s=tt-t['ttft']-r[3]if tt is not None and r else None,
        tokens_after=t['post'],pause_s=tt,correct8=good if c and t['post']>=8 else None,within=success,result=reason,
        final_state=t['end_state'],end_s=d['rounds'][-1][1]-cut,terminal_hosts=packed(z.endhosts))
def audit(out,orig=False):
    out.mkdir(parents=True,exist_ok=True)
    lock=load(Q/'diagnosis_lock.json')
    assert sha(Q/'diagnosis_lock.json')=='7e541eb5c285c169bd2fb1bbb93f97bfc0c7df28b2e8e843c46b3937bf88e4d6'
    if (Q.parent/'runtime').is_dir():
        for k,h in lock['frozen'].items():assert sha(Q.parent/k)==h,k
    else:
        for k,h in lock['frozen'].items():
            path=Q.parent/k
            if k.startswith('runtime/'):path=Q.parent/'freeze27/github'/k
            assert sha(path)==h,k
    pairs=[];cases=[];decisions=[];timeseries=[];runs=[];workers=[]
    for idx in range(24):
        x=read(Q/f'dry01/{idx:02d}.gz');y=read(Q/f'hardware/{idx:02d}.gz');j=x['job']
        assert y['job']==j
        versions=[('original',x,y)]
        if idx>=12 and not orig:
            for n in ['retry_clock','retry_device']:
                info=load(Q/n/'schedule.json')
                assert info['jobs'][idx-12]==j and info['repair']==sha(Q/'retry.py') and info['lock']==sha(Q/'diagnosis_lock.json')
            cx=read(Q/f'retry_clock/{idx:02d}.gz');cy=read(Q/f'retry_device/{idx:02d}.gz')
            for k in ['initial','events','stamps','pledge','bytes','cut','loss','rounds','shutdown']:assert cx[k]==x[k],(idx,k)
            assert cx['job']==cy['job']==j
            versions.append(('repeat',cx,cy))
        for name,m,a in versions:
            meta=dict(run=idx,version=name,**j)
            xx=Trace(m).run();yy=Trace(a).run()
            # Bound the first post-notification dispatch callback between detection and command start.
            upper=Trace(a,upper=True).run()
            assert [x['chosen']for x in upper.matches]==[x['chosen']for x in yy.matches]
            pairs.append(pair(meta,xx,yy))
            for source,w in [('modeled',xx),('observed',yy)]:
                r=dict(meta,source=source)
                verify_record(w)
                d=w.d
                if name=='original':
                    cached=Trace(d,restore=True).run()
                    assert cached.endqueue==w.endqueue
                    if idx>=12:assert cached.retry and not w.retry and len(w.endqueue)==1
                    else:assert not cached.retry and not w.endqueue
                else:
                    cached=w
                    assert len(d['rechecks'])==sum(w.retry.values())
                    assert all(5<=u<=d['cut']+5+1.e-6 for u,_,_ in d['rechecks'])
                first=d['rounds'][0]
                for hid,layout,active,q,obs in first[2]:
                    assert q['kind']=='call' and not active and q['end']-q['actual']==512
                    same_worker=[k for k,b in d['initial'].items() if b==hid]
                    workers.append(dict(r,worker=hid,sid=q['sid'],base=q['actual'],positions=q['end']-q['actual'],
                        reserved=sum(layout.values()),setup=d['setup'],prime_worker_sum=sum(d['setup_times'][h][1]for h in same_worker),
                        moved=obs.get('moved'),worker_time=obs['time'],slowest=obs['time']==max(row[4]['time']for row in first[2]),
                        round_start=first[0],round_end=first[1],controller_wait=first[1]-first[0]-obs['time']))
                for n,(sl,ok)in enumerate(w.ticks):
                    for sid,tt,stall,progress,bucket in sl:
                        decisions.append(dict(r,pass_no=n+1,second=d['ticks'][n][0],session=sid,wait=tt,blocking=stall,committed=progress,k20=bucket,accepted=packed([o for o in ok if o[0]==sid])))
                for v in w.times:timeseries.append(dict(r,**v))
                vals=[]
                for sid in d['loss']:
                    i=int(sid);v=report(w,i)
                    assert v['result'] in ['timely','late_restart','queued','first_and_notice','token_check']
                    if v['result']=='queued':
                        assert v['cold_calls']>=1 and all(e['chosen']is None for e in w.requests if e['session']==i)
                    v.update(replay_retry=cached.retry[i],replay_wait=int(('rec',i)in cached.endqueue))
                    cases.append(dict(r,**v));vals.append(v)
                gaps=np.concatenate([np.diff([t for t in ts if t<=d['cut']])*1e3 for ts in d['stamps'].values()])
                runs.append(dict(r,rounds=len(w.rows),losses=len(vals),correct_matches=sum(t['correct8']==True for t in vals),
                    clean_clients=sum(c['history']and c['same']for c in d['correct'].values()) if d['device'] else None,
                    timely=sum(t['within'] for t in vals),waiting=len(w.endqueue),rechecks=sum(w.retry.values()),shadow=sum(cached.retry.values()),
                    p99=np.percentile(gaps,99),tokens_s=sum(sum(t<=d['cut'] for t in ts)for ts in d['stamps'].values())/d['cut'],
                    charged_s=d['pledge']/1e6,cut=d['cut'],detected=d['kill']['detection'],complete=sum(q['end']-q['start']for _,_,rows in d['rounds']for _,_,_,q,_ in rows if q and q['kind']=='sb')))
    cases=pd.DataFrame(cases);pairs=pd.DataFrame(pairs);runs=pd.DataFrame(runs)
    old=runs[(runs.version=='original')&(runs.source=='observed')].copy()
    old['name']=old.arm.str.replace('-off','',regex=False)
    old['off']=old.arm.str.endswith('-off')
    matched=old.pivot(index=['case','name'],columns='off',values='p99')
    assert len(matched)==12 and (matched[False]<matched[True]).all()
    assert old.groupby('arm').timely.sum().eq(2).all() and old.rounds.sum()==3232
    assert len(cases.query("version=='original' and source=='observed'"))==32
    # The original pilot must retain the conflicting 2,688-position copy in its history.
    ex=cases.query("version=='original' and run==19 and source=='observed' and session==3").iloc[0]
    assert ex.ack==2688 and ex.evictable_free==7968 and ex.required==12512 and ex.waiting_end==1
    assert json.loads(ex.matching)[0]['chosen']==[[0,0]]
    assert (ex.retry,ex.replay_retry)==(0,4)
    for f,data in [('first_workers',workers),('loss_audit',cases),('divergence',pairs),('decision_times',decisions),('round_times',timeseries),('retry_summary',runs)]:csv(pd.DataFrame(data),out/(f+'.csv'))
    print(pairs.groupby('version')[['main_same','same','unordered_same','same_targets','common_receivers_equal','first_only_depth','same_model_first','same_device_first','same_model_depth','same_device_depth']].sum().to_string())
    print(runs.groupby(['version','source'])[['rounds','losses','correct_matches','timely','waiting','rechecks','shadow']].sum().to_string())
    print(cases.groupby(['version','source','result']).size().to_string())
if __name__=='__main__':
    if len(sys.argv)>1:audit(Q/sys.argv[1], 'orig'in sys.argv)
    else:
        with tempfile.TemporaryDirectory() as p:
            audit(Path(p))
            for f in Path(p).glob('*.csv'):
                pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(Q/'diagnostics'/f.name),check_exact=False,rtol=1e-8,atol=1e-9)
            print('Six clock and recovery tables reproduced.')
