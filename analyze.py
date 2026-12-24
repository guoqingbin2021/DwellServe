"""Recompute the locked comparisons. Partial inputs are only for internal consistency checks."""
import argparse,collections,gzip,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
J,L,P='keep_joint_marg','both_load_marg','lease_joint_marg'
G,H='keep_joint_gross','both_load_gross'
def read(panel,partial=False):
    raw=(panel/'lock.json').read_bytes()
    tag=hashlib.sha256(raw).hexdigest()
    cfg=json.loads(raw)
    days=[];events=[];exits=[];changed=[]
    assert len(cfg['tasks'])==162 and len(cfg['arms'])==11
    for task,k in cfg['tasks']:
        seed=task['seed']
        path=panel/f'{seed}-{k}-20.gz'
        if partial and not path.exists():continue
        z=json.loads(gzip.decompress(path.read_bytes()))
        assert z['tag']==tag and set(z['rows'])==set(cfg['arms'])
        paired={}
        for name,y in z['rows'].items():
            r=y['row'];s=y['seal'];ms=y['mask']
            assert r['seed']==seed and r['arm']==name and r['day']==task['day'] and r['site']==task['site']
            assert r['completed']==r['N']==len(ms) and r['peak']<=26000 and r['mean_mem']<=20+1.e-6
            assert r['gpu_us']<=3068456*r['N'] and s['ids_all']<=96561068*r['N']
            assert s['ids_all']==sum(s.get(c,0)for c in ('id_wire','recovery_wire','forward_id'))
            marks=(r['N'],r['turns'],r['digest'],r['timing'],frozenset(ms),frozenset(i for i,m in ms.items() if m&16))
            assert paired.setdefault('input',marks)==marks
            for i,key in enumerate(('A','D','A_drain','all_D')):
                assert sum(bool(m&(1<<i))for m in ms.values())==r[key]
            assert not any(m&2 and not m&1 for m in ms.values())
            if name!='hazard':
                assert s.get('mixed_us',0)+s.get('solo_us',0)==r['gpu_us']
                assert s.get('actual_extra',0)<=s.get('mixed_us',0)/1.e6+1e-5
                assert s.get('served',0)<=s.get('planned',0)
                assert s.get('actual_extra',0)<=s.get('front_pause',0)+1.e-5<=2*s.get('actual_extra',0)+1.e-4
                if name.endswith('_gross'):assert s.get('standalone_eq',0)<=r['gpu_us']
                if not name.startswith('legacyload'):
                    assert s.get('checked_prepaid',0)==r['gpu_us']
                    assert s.get('verified_holds',0)==s.get('suspends',0)
            ex=[e for e in y['detail']if e['loss']]
            assert r['exposed_exits']==len(ex) and r['loss']==sum(len(e['loss']) for e in ex)
            assert r['within']==sum(t['within'] for e in ex for t in e['loss'])
            assert abs(r['onsite']-sum(sum(t['within']for t in e['loss'])/len(e['loss']) for e in ex))<1e-7
            info=dict(k=k,site=r['site'],day=r['day'],seed=seed,arm=name)
            obs={};cnt=collections.Counter()
            for e in ex:
                ok=sum(t['within']for t in e['loss'])
                exits.append(dict(**info,host=e['host'],depart=e['loss'][0]['depart'],affected=len(e['loss']),ok=ok,fraction=ok/len(e['loss'])))
                for t in e['loss']:
                    assert t['within']==(t['ttft']+t['stall']<=1.)
                    if t['kind']!='gen':continue
                    identity=(e['host'],t['depart'],t['id'],t['call'])
                    assert identity not in obs
                    obs[identity]=int(t['within'])
                    slack=1.-t['ttft']-t['hold']
                    assert not t['within'] or slack>=-1e-8
                    cnt['instant']+=int(slack>=-1e-8)
                    cnt['late_before']+=int(t['ttft']>1)
                    cnt['ready']+=int(t['sb']>0)
                    events.append(dict(**info,host=e['host'],budget_left=slack,**t))
            assert (len(obs),sum(obs.values()))==(r['gen'],r['gen_ok'])
            paired[name]=(obs,{i for i,m in ms.items()if m&1})
            assert set(y['why'])=={uid for uid,v in ms.items() if v&1}
            why=collections.Counter(v[1] for v in y['why'].values())
            days.append(dict(**r,k=k,first_solo=why['solo'],first_admit=why['admit'],first_fault=why['fault'],instant=cnt['instant'],late_before=cnt['late_before'],ready=cnt['ready'],
                 solo_sessions=sum(bool(m&16)for m in ms.values()),**{c:s.get(c,0)for c in
                 'ids_all mixed_us solo_us actual_extra front_pause verified_holds held_s checked_chunks meter_seen meter_useful'.split()}))
        for a,b in [(J,L),(J,P),(L,P),(J,'jointsolid_joint_marg'),(J,'jointmenu_joint_marg'),(G,H)]:
            u,f=paired[a];v,g=paired[b];common=u.keys()&v.keys()
            changed.append(dict(seed=seed,k=k,arm=a,ref=b,common=len(common),win=sum(u[i]>v[i] for i in common),
                lose=sum(u[i]<v[i] for i in common),unique_left=len(u)-len(common),unique_right=len(v)-len(common),
                added_A=len(f-g),avoided_A=len(g-f)))
    d=pd.DataFrame(days)
    if not partial:
        assert len(d)==1782 and not d.duplicated(['seed','k','arm']).any() and d.day.nunique()==37
    return dict(days=d,events=pd.DataFrame(events),exits=pd.DataFrame(exits),changes=pd.DataFrame(changed))
def summarize(data,partial=False):
    d=data['days']
    fields='N first_solo first_admit first_fault turns A D A_drain all_D E gen gen_ok instant late_before ready onsite exposed_exits within loss gpu_us ids_all mixed_us solo_us actual_extra front_pause verified_holds held_s checked_chunks meter_seen meter_useful solo_sessions wait1'.split()
    def agg(keys):
        gb=d.groupby(keys)
        z=gb[fields].sum()
        z['G']=100*z.gen_ok/z.gen
        z['T']=100*z.onsite/z.exposed_exits
        z['bound']=100*z.instant/z.gen
        z['Arate']=100*z.A/z.N
        z['Drate']=100*z.D/z.N
        z['memory']=gb.mean_mem.mean()
        z['peak']=gb.peak.max()
        z['p99median']=gb.wait99.median()
        z['gpu_per_arrival']=z.gpu_us/1e6/z.N
        return z.reset_index()
    data['summary']=agg(['k','arm'])
    data['sites']=agg(['site','k','arm'])
    e=data['events'].copy()
    # Ordered diagnostic categories, no assumption that a checkpoint suffices.
    e['status']=np.select([e['within'],e['budget_left'] < -1e-8,e['sb']==0],
                           ['timely','no_slack','unconfirmed'],default='with_prefix')
    data['loss_breakdown']=e.groupby(['arm','k','status']).size().unstack(fill_value=0).reset_index()
    data['overlap']=data['changes'].groupby(['arm','ref','k']).sum(numeric_only=True).drop(columns=['seed']).reset_index()
    hw=[json.loads(row)for row in (ROOT/'evidence/device/pairs.jsonl').read_text().splitlines()]
    assert len(hw)==18 and len({(u['b'],u['prefix'],u['gap'])for u in hw})==18
    assert all(u['same_fg'] and u['warm_match'] and u['cold_match'] and not u['layers']for u in hw)
    gpu=pd.json_normalize(hw)
    gpu['extra']=gpu.mixed_s-gpu.fg_s
    for kind in ('warm','cold'):
        gpu[kind+'_cut']=gpu['external.'+kind]<=1
        gpu[kind+'_call']=gpu['external.'+kind]+gpu.primary_ttft+.295<=1
    data['hardware']=gpu
    if partial:return
    ds=sorted(d.day.unique());n=len(ds)
    ix=np.random.default_rng(92704).integers(n,size=(30000,n))
    w=np.zeros((len(ix)+1,n),dtype=float)
    np.add.at(w,(np.arange(len(ix))[:,None],ix),1)
    w[-1]=1
    ci=[];z={}
    for (k,a),g in d.groupby(['k','arm']):
        q=g.groupby('day')[fields].sum().reindex(ds,fill_value=0)
        x=pd.DataFrame(w@q.to_numpy(),columns=fields)
        z[k,a]=dict(G=100*x.gen_ok/x.gen,A=x.A,A_drain=x.A_drain,D=x.D,Arate=100*x.A/x.N,
                     T=100*x.onsite/x.exposed_exits,bound=100*x.instant/x.gen)
    for (k,a),m in z.items():
        for b in ['self']+([v for l,v in z if l==k and v!=a] if a in (J,L,G) else []):
            for metric,t in m.items():
                r=t if b=='self' else t-z[k,b][metric]
                vals=r.iloc[:-1].dropna()
                lo,hi=np.percentile(vals,[.5,99.5])
                ci.append(dict(k=k,arm=a,ref=b,metric=metric,estimate=r.iloc[-1],lo=lo,hi=hi,n=len(vals)))
    data['intervals']=pd.DataFrame(ci)
    t=data['summary'].set_index(['k','arm'])
    def clears(a,b,band):
        return all(t.loc[(k,a),'G']>60 and (not band or t.loc[(k,a),'G']>=t.loc[(k,b),'G']-2)
                   and all(t.loc[(k,a),c]<=t.loc[(k,b),c] for c in ('A','A_drain')) for k in (4,8))
    data['decision']=pd.DataFrame([dict(choice=J if clears(J,L,True)else L if clears(L,P,False)else 'neither')])
def run(panel,out,partial=False):
    data=read(panel,partial)
    summarize(data,partial)
    out.mkdir(exist_ok=True,parents=True)
    for name,df in data.items():
        df.to_csv(out/(name+'.csv'),index=False,float_format='%.11g',lineterminator='\n')
    print(len(data['days']),'runs checked')
    if not partial:print('Choice',data['decision'].iloc[0,0])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'derived')
    p.add_argument('--panel',type=Path,default=ROOT/'evidence/panel')
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    run(a.panel,a.out,a.partial)
