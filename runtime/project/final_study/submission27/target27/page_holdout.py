"""Final matched test of the incremental memory allocator and its off ablation."""
from pages import *
Q=P/'page_test'
load_new=importlib.util.spec_from_file_location("ds_page_bank",Q/"bank.py")
new=importlib.util.module_from_spec(load_new)
load_new.loader.exec_module(new)
def paired_run(arg):
    j,k,arms,tag=arg;name=f"{j['seed']}-{k}.gz";f=P/'memory'/name
    if f.exists():assert read(f)['tag']==tag;return
    raw,_=new.fresh(j);b,_=thin(j,raw,k)
    h=mod.refresh(j,[(g,t,None,m,u)for g,t,end,m,u in b[3]])
    p=checked(j,b,h)
    flags={a:{}for a in arms};aux={}
    def model(a):
        class Measure(policy_for(j,p,a)):
            def summary(self,*args):
                z=super().summary(*args)
                aux[a]=dict(self.page_stats)
                return z
        return paired(Measure,flags[a])
    rows=execute(j,k,b,h,arms,model)
    for a,t in rows.items():
        assert len(flags[a])==t['row']['N']
        for i,fld in enumerate(('A','D','A_drain','all_D')):
            assert sum(bool(z&(1<<i))for z in flags[a].values())==t['row'][fld]
    masks={}
    for arm in arms[:-1]:
        a=flags[arm];b=flags['chosen_protect']
        assert a.keys()==b.keys()and all(a[i]//16==b[i]//16 for i in a)
        masks[arm]=Counter(str(32*a[i]+b[i])for i in a)
    v.emit(f,dict(tag=tag,rows=rows,masks=masks,allocations=aux))
def start_page():
    cfg=read(Q/'rule.json')
    for o,h in cfg['prior'].items():assert v.digest(P/o)==h
    hold=read(Q/'holdout.json')
    for o,h in hold['sources'].items():assert v.digest(Q/o)==h
    jobs=new.heldout();assert jobs==[(phase,j)for phase,j in hold['tasks']]
    group={(j['site'],j['day']) for j in panel()}
    sel=[(j,k)for _,j in jobs for k in ([4,8]if (j['site'],j['day'])in group else [4])]
    assert len(sel)==386
    sizes={(x['site'],x['day']):x['hosts'] for x in check().values()}
    sel.sort(key=lambda pair:-pair[1]*sizes[pair[0]['site'],pair[0]['day']])
    launch('memory',cfg['arms'],paired_run,int(sys.argv[1]),full+['choice.json','forecast.py','confirm.py','pages.py','pages/lock.json','page_holdout.py']+['page_test/'+n for n in ['split.py','bank.py','issues.json','tasks.json','rule.json','holdout.json']],sel)
if __name__=='__main__':start_page()
