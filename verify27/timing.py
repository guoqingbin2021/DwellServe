"""Equal-work and process-exit validation. Only recorded local clock intervals are subtracted."""
from post import *
import hashlib,statistics
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gaps(x,wall,b):
    x=np.array(x)*1000
    assert min(x)>0 and wall>0
    return dict(gaps=len(x),steps_s=len(x)/(b*wall),tokens_s=len(x)/wall,TPOT=x.mean(),p50=np.median(x),p95=np.percentile(x,95),p99=np.percentile(x,99),maximum=x.max(),over100=np.mean(x>100))
def diff(d,which,metrics,ref,exp,idx):
    arr=[]
    keys=sorted(d['mode'].unique())
    for m in keys:
        if m==ref:continue
        def part(s):return d[d['mode']==s].set_index(idx).sort_index()
        a,b=part(m),part(ref)
        assert a.index.equals(b.index) and len(a)==exp and not a.index.duplicated().any()
        mat=matrix(len(a))
        for w in metrics:
            u=a[w].astype(float).values-b[w].astype(float).values
            assert np.isfinite(u).all()
            delta=mat@u/exp
            l,h=np.quantile(delta[1:],[.025,.975])
            arr.append(dict(panel=which,mode=m,ref=ref,n=exp,metric=w,mean=delta[0],lo=l,hi=h,positive=(u>0).sum(),negative=(u<0).sum(),ties=(u==0).sum()))
    return arr
def steady(out):
    path=Q/'steady';design=load(path/'design.json')
    assert design['engine']==sha(T/'engine/workers.py') and design['protocol']==sha(Q/'protocol.json') and design['code']==sha(Q/'steady.py')
    rows=[];rates=load(path/'rates.json')
    for o,(r,b,m) in enumerate(design['jobs']):
        f=load(path/f'{r}-{b}-{m}.json');ctrl=load(path/f'{r}-{b}-idle.json')
        assert (f['r'],f['b'],f['mode'])==(r,b,m) and f['raw']==ctrl['raw']
        assert len(f['events'])==len(f['gaps'])==len(f['steps'])==160
        assert sum(v[2]-v[1]for v in f['launches'])==f['work']==(0 if m=='idle' else 3968)
        fg=f['steps']==ctrl['steps'];match=f['ref8']==ctrl['ref8']
        rows.append(dict(order=o,rep=r,b=b,mode=m,foreground=fg,continuation=match,work=f['work'],launches=len(f['launches']),wall_s=f['wall'],
           extra_s=f['wall']-ctrl['wall'],device_s=sum(f['events']),device_extra_s=sum(f['events'])-sum(ctrl['events']),
           **gaps(np.repeat(f['gaps'],b),f['wall'],b)))
    d=pd.DataFrame(rows)
    for (b,m),part in d.groupby(['b','mode']):
        if m!='idle':assert rates[f'{b}-{m}']==max(1.e-6,statistics.median(part.extra_s)/3968)
    csv(d,out/'steady.csv')
    print('steady',len(d),'matches',sum(d.foreground),sum(d.continuation))
    return diff(d,'fixed',['extra_s','device_extra_s','steps_s','p99','maximum','over100'],'s128',12,['b','rep'])
def run(z,uid):
    j=z['job'];v=z['receiver'];b=j['b']
    ts=np.asarray(v['stamps'][1:]);starts=np.asarray(v['first']);pre=ts<=v['arrived']
    assert v['admitted']and z['exitcode']!=0 and len(v['live'])-1==len(ts)==len(v['modes'])
    assert len(ts)>sum(pre)>0 and len(starts)==b
    assert z['confirmed']==v['prefix']==(z['ack'][-1][0]if z['ack']else 0)
    assert v['at_cut']==z['confirmed']//128*128 and all(u[1]<=z['cut'] for u in z['ack'])
    assert sum(t[1]-t[0]for t in v['segments'])==v['end']-v['at_cut'] and v['end']==j['ctx']+j['n']
    assert z['correct']==(z['committed_ok']and z['expected']==v['continuation'])and len(z['expected'])==8
    assert abs(z['pause_s']-(z['times'][0][1]-z['issue']+z['arrival']-z['cut']))<2.e-7
    r=dict(shape=j['id'],order=uid,mode=j['mode'],b=b,ctx=j['ctx'],cut=j['n'],tick=j['tick'],ttft_s=z['ttft'],pause_s=z['pause_s'],
           detect_s=z['detected']-z['cut'],exit_to_token_s=z['cut_s'],ok=z['correct'],timely=int(z['correct']and z['pause_s']<=1),
           confirmed=z['confirmed'],usable=v['at_cut'],computed=v['processed'],suffix=v['end']-v['at_cut'],offered=v['goal'],
           standby_launches=sum(v['modes']),pre_bytes=sum(z['pre_bytes']),post_bytes=sum(z['post_bytes']),peak=v['peak'])
    for a,t,stop in [('pre',ts[pre],v['arrived']),('all',ts,ts[-1])]:
        values=gaps(np.concatenate([np.diff(np.r_[s,t])for s in starts]),stop-v['initial'],b)
        r[a+'_steps']=len(t)
        for k,w in values.items():r[a+'_'+k]=w
    r['responsive']=int(r['pre_p99']<=100)
    r['joint_pass']=r['responsive']*r['timely']
    r['responsive_usable']=r['usable']*r['responsive']
    return r
def live(out):
    path=Q/'live';p=load(path/'plan.json');roster=load(path/'roster.json')
    for k,f in dict(protocol=Q/'protocol.json',code=Q/'chunk.py',rates=Q/'steady/rates.json',net=T/'net.py',worker=T/'engine/workers.py').items():assert sha(f)==p[k],k
    rates=load(Q/'steady/rates.json')
    rows=[];old=[]
    for host in ['a10','a40']:
        for o,j in enumerate(load(T/host/'roster.json')):
            z=load(T/host/('%02d-%s.json'%(j['id'],j['mode'])))
            old.append(dict(host=host,**run(z,o)))
    csv(pd.DataFrame(old),out/'earlier_gaps.csv')
    for o,j in enumerate(roster):
        z=load(path/('%02d-%s.json'%(j['id'],j['mode'])));v=z['receiver']
        ctrl=load(T/'a40'/('%02d-cold.json'%j['id']))
        assert z['job']==j==dict(ctrl['job'],mode=j['mode'])
        r=run(z,o)
        r['source_match']=all(z[k]==ctrl[k] for k in ['given','expected','primary_digest'])
        a=ctrl['receiver']['live'];b=v['live'];n=min(len(a),len(b))
        r['common_steps']=n
        r['same_foreground']=a[:n]==b[:n]
        g=np.array(v['gpu']);h=np.array(v['modes'],dtype=bool)
        assert len(g)==len(h) and len(v['recgpu'])==len(v['segments'])
        assert v['price']==rates[str(j['b'])+'-'+j['mode']]*v['width']
        assert abs(v['spent']-v['price']*sum(h))<1e-7 and v['spent']<=2+1e-9
        assert all(top<=j['ctx']+n for top,_,_,_,n in z['offers'])
        r.update(bill_s=v['spent'],width=v['width'],nominal=sum(h)*v['width'],device_pre_s=g[:r['pre_steps']].sum(),
                 with_work_s=g[h].sum(),resume_device_s=sum(v['recgpu']),total_device_s=g.sum()+sum(v['recgpu']))
        rows.append(r)
    d=pd.DataFrame(rows)
    csv(d,out/'width.csv')
    print(d.groupby('mode')[['ok','source_match','same_foreground','timely','responsive','joint_pass','usable','responsive_usable']].sum().to_string())
    print(d.groupby('mode')[['pre_gaps','pre_p99','pre_TPOT','pre_maximum','pre_steps_s','pause_s','bill_s']].median().round(3).to_string())
    return diff(d,'exit',['timely','responsive','joint_pass','usable','responsive_usable','pre_steps_s','pre_p99','pre_over100','pause_s','bill_s'],'s128',18,['shape'])
if __name__=='__main__':
    out=Q/sys.argv[1];out.mkdir(exist_ok=True,parents=True)
    data=steady(out)
    if 'fixed'not in sys.argv:data+=live(out)
    csv(pd.DataFrame(data),out/'timing.csv')
