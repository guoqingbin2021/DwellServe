"""Dataset contract for the eligibility/survival learner and single-action feedback."""
from decision_fork import DIR,OUT,HERE,readz,stamp,plan,corefile,pairfile,sha,savez
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import hashlib,random
DATA=DIR/'learning'
FIELDS="""generating turn context session_age gen_age observed_output live_confirmed slack old_missing old_serial_s base_prefix mem_need spare_mem spare_work credits live_reserve_s work_fee wire_tokens build_s send_queue receive_queue spare_after window_left hosts running live_streams global_mass src_age dst_age src_queue dst_queue src_prim dst_prim src_gen dst_gen dst_backups dst_free src_backups existing src_risk30 src_risk60 src_risk300 dst_risk30 dst_risk60 dst_risk300""".split()
FIELDS_SIMPLE="""build_s work_fee wire_tokens old_missing src_risk30 src_risk60 src_risk300 dst_risk30 dst_risk60 dst_risk300""".split()
IDENT=['seed','index','panel','group','session','split','site','domain','day']
TARGETS=['room','owner_first','reachable_exposure']
PAIRED=['finished','own_D','others_D','own_A','others_A','delta_D','delta_A','delta_late','delta_bytes','delta_gpu_s','delta_area','delta_loss']
def spec():
    s=plan();rows=[]
    days={j['day'] for j in s['jobs'] if j['domain']=='trace'}
    # Reserve last observed day per site. Cross-site copies of any such date also excluded.
    tune={max(j['day'] for j in s['jobs'] if j['site']==site)for site in ('jpl','caltech','palo')}
    for j in s['jobs']:
        seed=j['seed']
        syn=j['domain']!='trace'
        if syn:
            reserve=seed in sorted(q['seed'] for q in s['jobs'] if q['domain']==j['domain'])[-2:]
        else:reserve=j['day'] in tune
        rows.append(dict(site=j['site'],panel='synthetic' if syn else 'trace',domain=j['domain'],day=j['day'],
            seed=seed,split='monitor' if reserve else 'fit',group=('s-'+str(seed)) if syn else ('t-'+j['day'])))
    meta=pd.DataFrame(rows)
    assert len(meta)==24 and meta.groupby('group').split.nunique().max()==1
    assert all(set(g.split)=={'fit','monitor'} for _,g in meta.groupby(['domain','site']))
    return dict(roles=rows,online=FIELDS,comparison=FIELDS_SIMPLE,targets=TARGETS,intervention=PAIRED,
        paired_sign='intervention minus no intervention; negative delta_D or delta_A is better',
        controls=sha(DIR/'plan.json'),catalogues={str(j['seed']):sha(corefile(j['seed'])) for j in s['jobs']},
        source=sha(Path(__file__)),pilot="""Check labels only from preexisting development schedules. Latest development date at each site and last two original seeds per synthetic regime reserved for future monitor only. No claims of unseen tasks/dates. Report grouped out-of-fold diagnostic on fit groups. Use equal schedule weight within panel, weight sessions equally within schedule, rows equally within session. Single intervention sampled uniformly from catalogue (48 per schedule); paired effect diagnostics equal schedule then draw. A single simple probe: HistGradientBoostingClassifier 40 steps, depth 3, 7 leaves, min leaf 20 and L2 1, no internal early stop or search, compare training-fold prior and same learner limited to duration/fee/volume and source/receiver historical risk scores. Also evaluate within-panel constant. Record all target losses and AP. Use date/seed groups for paired uncertainty. A supported first-stage target requires both classes across training groups and signal beyond prior on held-out development groups. Separate a broad joint safety target from a single useful subtask. Joint action learning requires positive and negative interventions in multiple independent groups, causal effects on selected user distinguishable from changes in others; no inference of online benefit from feasibility alone. No formal optimization or tuning from the monitor split. Smoke test may backpropagate on diagnostic batches only, save no production weights.""")
def lock():
    DATA.mkdir(exist_ok=True)
    p=DATA/'protocol-clarified.json'
    s=spec()
    first=json.loads((DATA/'protocol.json').read_bytes())
    assert first['source']==sha(DATA/'value_data_before_drain.py')
    assert all(s[k]==v for k,v in first.items() if k!='source')
    s['original']=sha(DATA/'protocol.json')
    s['completion_note']='Window completion remains primary. Retain post-window completion separately after checking the two original timestamps; no outcome trials repeated.'
    if not p.exists():
        with p.open('x',encoding='utf-8')as f:json.dump(s,f,indent=2)
    assert json.loads(p.read_bytes())==s
    return s
def write(p,t):
    if p.exists():
        old=pd.read_csv(p)
        assert len(t)==len(old) and t.columns.tolist()==old.columns.tolist()
        assert np.allclose(old.select_dtypes(include='number'),t.select_dtypes(include='number'),equal_nan=True)
        return
    tmp=p.with_suffix('.part')
    t.to_csv(tmp,index=False,compression='gzip',encoding='utf8')
    tmp.replace(p)
def catalogue():
    s=lock();index=[];features=[];labels=[]
    for info in s['roles']:
        sid=info['seed'];v=readz(corefile(sid))
        assert len(v['x'])==len(v['y']) and v['job']['seed']==sid
        seen=set()
        expected=sorted(random.Random(771077+sid).sample(range(len(v['x'])),min(48,len(v['x']))))
        assert v['draw']==expected
        for i,(x,y) in enumerate(zip(v['x'],v['y'])):
            f=x['features']
            assert set(f)==set(FIELDS)
            assert f['spare_work']+1.e-8>=f['work_fee'] and f['spare_mem']>=f['mem_need']
            assert f['context']>f['base_prefix'] and f['old_serial_s']>1 and x['origin']!=x['dest']
            assert all(0<=f[k]<=1 for k in FIELDS if '_risk' in k)
            assert y['life_s']>0 and y['room']==int(y['life_s']>=f['build_s'])
            assert y['reachable_exposure']==y['room']*y['owner_first']
            key=(x['sid'],x['k'],int(f['generating']))
            assert key not in seen;seen.add(key)
            index.append(dict(**info,index=i,session=str(sid)+'-'+str(x['sid']),signature=stamp(x),draw=int(i in expected)))
            features.append(f);labels.append(y)
    u=pd.DataFrame(index)
    x=pd.DataFrame(features,columns=FIELDS);y=pd.DataFrame(labels)
    assert np.isfinite(x.to_numpy()).all() and np.isfinite(y.to_numpy()).all()
    assert u.session.nunique()==u[['session','split']].drop_duplicates().shape[0]
    assert not u.duplicated(['seed','index']).any() and not set(FIELDS)&(set(u.columns)|set(y.columns))
    write(DATA/'index.csv.gz',u);write(DATA/'features.csv.gz',x);write(DATA/'future.csv.gz',y)
    print(u.groupby(['panel','split']).agg(rows=('seed','size'),sessions=('session','nunique'),clusters=('group','nunique'),schedules=('seed','nunique'),actions=('draw','sum')).to_string())
def samples():
    u=pd.read_csv(DATA/'index.csv.gz')
    x=pd.read_csv(DATA/'features.csv.gz',dtype='float64')
    y=pd.read_csv(DATA/'future.csv.gz')
    assert list(x.columns)==FIELDS and len(x)==len(u)==len(y) and np.isfinite(x.to_numpy()).all()
    return u,x,y
def actions():
    spec=lock()
    u,x,y=samples()
    t=u[u.draw==1].copy()
    result=[]
    for r in t.itertuples():
        a=readz(pairfile(r.seed,r.index))
        assert a['signature']==r.signature and a['seed']==r.seed and a['index']==r.index
        end=61200 if r.panel=='trace' else 1200
        at=a['label']['done']
        assert a['direct_completion'] in (0,1) and int(at is not None and at<end)==a['direct_completion']
        assert all(a[k]==a['own_'+k]+a['others_'+k] for k in ('D','A'))
        result.append(dict(finished=a['direct_completion'],after_window=int(at is not None and at>=end),done_any=int(at is not None),own_D=a['own_D'],others_D=a['others_D'],own_A=a['own_A'],others_A=a['others_A'],
            delta_D=a['D'],delta_A=a['A'],delta_late=a['new_late']-a['saved_late'],delta_bytes=a['charged_network_gb']*1e9,
            delta_gpu_s=(a['total_work_h']+a['R'])*3600.,delta_area=a['area'],delta_loss=a['loss'],
            saved_D=a['saved_D'],new_D=a['new_D'],extra_gb=a['build_network_gb'],new_A=a['new_A'],saved_A=a['saved_A']))
    out=pd.DataFrame(result)
    assert len(out)==1152 and np.isfinite(out.to_numpy()).all()
    out.insert(0,'row',t.index.to_numpy());write(DATA/'single-action.csv.gz',out)
    print('matched paired counterfactuals',len(out),'one decision per run')
def paired():
    u,x,y=samples()
    a=pd.read_csv(DATA/'single-action.csv.gz')
    take=a.pop('row').to_numpy()
    assert np.array_equal(np.where(u.draw)[0],take)
    return u.loc[take].reset_index(drop=True),x.loc[take].reset_index(drop=True),a
if __name__=='__main__':
    if 'pairs' in sys.argv:actions()
    else:catalogue()
