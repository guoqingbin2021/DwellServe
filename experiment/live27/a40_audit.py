"""Recompute live paired evidence, predictions and per-stream observations."""
import json,statistics,math,sys,collections
from pathlib import Path
import numpy as np
import pandas as pd
from plan import R,H,sha,save
from counterclock import estimate,fit,front_clock,replay_quote,fragment_cost,fclock
F=R/'measured'
plan=json.loads((R/'plan.json').read_bytes())
def median(values):return statistics.median(values) if len(values)else float('nan')
def q99(v):return float(np.quantile(v,.99)) if len(v)else float('nan')
def table(z):
    j=z['job'];n=j['n'];b=j['b'];ctx=j['ctx']
    assert z['exitcode'] not in (None,0)
    assert z['t0']<=z['issue']<=z['primary_at']<=z['times'][0][0]
    assert z['times'][-1][-1]<=z['cut']<=z['terminate']<=z['detected']
    assert z['tag']==sha(R/'plan.json') and len(z['times'])==n
    assert all(x<=y<=z['cut'] for x,y in z['times'])
    assert len(z['expected'])==8
    assert z['shared']==min(len(z[k]['live'])for k in ('warm','cold'))
    s=z['shared']
    assert z['fg_equal']==(z['warm']['live'][:s]==z['cold']['live'][:s])
    assert z['confirm']==(z['acks'][-1][0] if z['acks'] else 0)
    assert all(a[2]<=a[1]<=z['cut'] for a in z['acks'])
    assert all(a[1]>=z['cut']for a in z['late'])
    assert all(z['times'][n0-1][1]<=sent<=done<=z['cut'] and target<=ctx+n0-1
               for target,sent,done,length,n0 in z['offers'])
    assert sum(a[3]for a in z['offers'])==z['warm']['goal']
    assert len(z['warm']['acks'])==len(z['acks'])+len(z['late'])
    assert all(a[0]==c[0] and a[1]==c[2] for a,c in zip(z['warm']['acks'],z['acks']+z['late']))
    assert z['cold']['prefix']==z['cold']['goal']==z['cold']['processed']==0
    assert z['warm']['prefix']==z['confirm']
    assert sum(x+3512 for x in j['fg'])+ctx+3512<=26000
    ttft=z['times'][0][1]-z['issue'];detect=z['detected']-z['cut']
    dt=(z['times'][-1][1]-z['times'][0][1])/(n-1)
    basefg,fstep=front_clock(j)
    warm=z['warm'];cold=z['cold']
    rows=[];stream=[];stepdata=[]
    for kind,u in [('warm',warm),('cold',cold)]:
        assert u['device']==j[kind] and u['b']==b
        assert z['detected']<=u['dispatch'][0]<=u['arrived']<=u['loaded']<=u['token'][1]<=u['token'][2]
        assert u['end']==ctx+n and u['at_cut']==u['prefix']//128*128 and u['prefix']<=u['processed']<=u['goal']
        correct=(u['continuation']==z['expected'] and u['continuation'][0]==u['token'][0] and z['matched_commit'])
        assert u['correct']==correct
        assert u['cut_s']==u['token'][2]-z['cut'] and u['pause_s']==ttft+u['cut_s']
        expected=u['at_cut'];x=0.
        for left,right,t0,t1 in u['segments']:
            assert left==expected and right==min(left+1024,u['end']) and u['loaded']<=t0<=t1<=u['token'][1]
            x+=t1-t0;expected=right
        assert expected==u['end']
        stamps=u['stamps'];modes=u['modes'];work=u['work']
        assert len(stamps)==len(u['live'])==len(work)+1==len(modes)+1
        assert len(u['live'][0])==b
        assert all(x<y for x,y in zip(stamps,stamps[1:]))
        assert sum(modes)==len(u['acks'])
        assert len(u['first'])==b
        assert all(a[1]==stamps[a[2]]for a in u['acks'])
        solo=[];mix=[];delta=[];ratio=[];p=0
        for i,(m,t) in enumerate(zip(modes,work)):
            end=stamps[i+1]
            before=end<=z['cut']
            if m:
                done=u['acks'][len(mix)][0]
                assert 0<done-p<=124
                cost=fclock.increment(p,124)
                mix.append(t)
                if before:
                    ratio.append(t/(fstep+cost))
                    if i<len(cold['work']) and cold['stamps'][i+1]<=z['cut']:
                        delta.append(t-cold['work'][i])
                        stepdata.append(dict(id=j['id'],b=b,phase=j['phase'],idx=i,previous=p,new=done,
                            extra=t-cold['work'][i],quote=cost,mixed=t,plain=cold['work'][i]))
                p=done
            elif before:solo.append(t)
        assert p==u['processed']
        cgaps=[];ngaps=[]
        for i in range(b):
            ts=[u['first'][i]]+stamps[1:]
            gap=np.diff(ts)
            lat=ts[0]-z['t0']
            full=lat+x
            ngaps.extend(gap)
            cgaps.extend(g for g,h in zip(gap,ts[1:]) if h<=z['cut'])
            stream.append(dict(id=j['id'],phase=j['phase'],b=b,kind=kind,stream=i,ttft=lat,
                max_gap=float(max(gap)),p99=q99(gap),segments=len(u['segments']),exclusive=x,
                first_late=int(lat>1),stall_late=int(full>1),long_gap=int(max(gap)>1)))
        direct,plain,m=replay_quote(j,u['prefix'])
        assert m==len(u['segments'])
        delay=u['token'][2]-z['detected']
        predicted=estimate(j,kind=='warm')
        target=ctx+n
        ids_to_receiver=sum(a[3]for a in z['offers'])if kind=='warm'else 0
        pay=fragment_cost(u['goal'])
        assert pay<(1+b)*3.068456 and u['goal']+512<=.2*3*26000
        admitted=sum(1 for t in stamps[1:]if t<=z['cut'])
        suspended=sum(t['stall_late']for t in stream[-b:])
        hit=bool(u['pause_s']<=1 and correct)
        rows.append(dict(id=j['id'],pair=j['pair'],phase=j['phase'],kind=kind,card=u['device'],b=b,ctx=ctx,x=j['x'],n=n,tick=j['tick'],
            eligible=bool(z['offers']),ttft=ttft,decode=dt,detect=detect,notice_call=z['terminate']-z['cut'],
            signal=u['arrived']-z['detected'],service=u['token'][1]-u['loaded'],dispatch_to_token=delay,
            post_h2d=u['loaded']-u['arrived'],return_to_cpu=u['token'][-1]-u['token'][1],
            cut=u['cut_s'],pause=u['pause_s'],correct=correct,primary_ok=z['matched_commit'],fg_equal=z['fg_equal'],
            timely=int(hit),cut_timely=int(u['cut_s']<=1 and correct),notice295=int(ttft+.295+delay<=1 and correct),
            startup_margin=1-ttft-detect,processed=u['processed'],target=u['goal'],ack=u['prefix'],kept=u['at_cut'],tail=target-u['at_cut'],
            offered_steps=sum(modes),acked_steps=len(z['acks'])if kind=='warm'else 0,postcut=u['processed']-u['prefix'],
            extra_protected=ids_to_receiver,log_ids_sent=ids_to_receiver+target,log_bytes_i32=4*(ids_to_receiver+target),
            reserved=pay,excl=x,fg_solo=median(solo),fg_first_max=max(u['first'])-z['t0'],fg_max=max(ngaps),fg_p99=q99(ngaps),
            fg_pre_p99=q99(cgaps),fg_steps=admitted,fg_steps_s=admitted/(z['cut']-z['t0']),fg_over1=suspended,
            fg_delta=median(delta),mix_ratio=median(ratio),paired_steps=len(delta),peak=u['peak'],
            model_fg_first=basefg,model_fg_step=fstep,fixed_cost=direct,base_compute=plain,interleaved=plain+(m-1)*fstep,
            total_curr_miss=int(not hit)+suspended,**{'raw_'+k:v for k,v in predicted.items()}))
    return rows,stream,stepdata
def export(df,p):
    df.to_csv(p,index=False,float_format='%.11g',lineterminator='\n')
def main(output,partial=False):
    assert all(sha(H/p)==h for p,h in plan['programs'].items())
    assert len(plan['jobs'])==36
    allrows=[];streams=[];steps=[];pool={}
    for j in plan['jobs']:
        f=F/f"{j['id']:03d}.json"
        if partial and not f.exists():continue
        z=json.loads(f.read_bytes());assert z['job']==j
        rows,front,inc=table(z)
        allrows.extend(rows);streams.extend(front);steps.extend(inc)
        pool[j['id']]=j
    out=Path(output);out.mkdir(exist_ok=True,parents=True)
    frame=pd.DataFrame(allrows)
    if len(frame[frame.phase=='cal'])==36:
        fit0=fit(frame[frame.phase=='cal'])
        save(out/'coefs.json',fit0)
        for v in allrows:
            pred=estimate(pool[v['id']],v['kind']=='warm',fit0)
            v.update({'fit_'+k:t for k,t in pred.items()})
            v['conditional_fit']=fit0['service']*v['fixed_cost']
            v['interleaved_fit']=v['base_compute']*fit0['first']+(math.ceil(v['tail']/1024)-1)*v['model_fg_step']*fit0['front'+str(v['b'])]
        frame=pd.DataFrame(allrows)
    if not partial:assert len(frame)==72 and len(streams)==108
    export(frame,out/'pairs.csv');export(pd.DataFrame(streams),out/'front.csv')
    export(pd.DataFrame(steps),out/'steps.csv')
    print(len(frame)//2,'paired failures checked')
    print(frame.groupby('kind')[['correct','fg_equal','timely','cut_timely','notice295','fg_over1']].sum().to_string())
if __name__=='__main__':main(R/sys.argv[1],'--partial'in sys.argv)
