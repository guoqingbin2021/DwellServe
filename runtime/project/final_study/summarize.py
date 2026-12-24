import json,gzip,hashlib,sys,os,math,csv
from pathlib import Path
import numpy as np,pandas as pd
from trial import *
p=ROOT
old={'duration.release':'room','duration.keep':'keep','duration.old':'duration','duration.only':'clear','rank.old':'rank','spread.old':'spread','rank.release':'room_rank','spread.release':'room_spread','flat.release':'room_flat','flat.old':'flat'}
def flatten(j,method,grid,z,phase):
    fields=['N','D','A','E','exposed_exits','onsite','loss','within','total_work_h','charged_network_gb','R','mean_mem','ttft_p99','D_not_pre_late','A_all_turns','digest','timing_digest','exits','peak','site','day','seed']
    t={k:z[k]for k in fields}
    assert all(j[k]==t[k] for k in ('day','site','seed'))
    assert (z['mem'],z['work'],z['speed'])==GRID[grid]
    assert t['peak']<=26000 and 0<=z['D']<=z['A']<=z['N']
    if z.get('method')==method and z.get('grid')==grid:assert z['protocol']==sha(ROOT/'trial.py')
    t.update(panel=phase,method=method,grid=grid,gpu=z['R']+z['total_work_h'],steps=z.get('changes',{}).get('steps',0),released=z.get('changes',{}).get('released',0))
    return t
def record(j,method,grid):
    f=file(j,method,grid)
    if f.is_file():z=read(f)
    else:
        assert grid=='m20'
        z=result(j,old[method])
    return flatten(j,method,grid,z,phase(j))
def dev():
    plan=protocol();records=[]
    seeds=set(q['seed']for q in plan['sweep'])
    for j in alljobs():
        methods=['duration.step']+list(old)
        for mode in methods:records.append(record(j,mode,'m20'))
        if j['seed']in seeds:
            for grid in GRID:
                for mode in plan['grid_methods']:
                    if grid!='m20'or mode not in methods:records.append(record(j,mode,grid))
    t=pd.DataFrame(records)
    assert t.groupby('seed')[['digest','timing_digest','N','exits']].nunique().max().max()==1
    assert len(t)==180*11+36*(7*6+2)
    t.to_csv(p/'dev.csv',index=False)
    a=agg(t[t.grid=='m20'],['panel','method'])
    a.to_csv(p/'dev_main.csv',index=False)
    b=agg(t[t.seed.isin(seeds)&t.method.isin(plan['grid_methods'])],['grid','method'])
    assert set(b.jobs)=={36}
    b.to_csv(p/'grid.csv',index=False)
    show(a)
    for metric in ['D','A','exit_pct']:
        print(b.pivot(index='grid',columns='method',values=metric).round(2).to_string())
def agg(t,keys):
    a=t.groupby(keys).agg({**{k:'sum'for k in ['N','D','A','E','exposed_exits','onsite','loss','within','gpu','charged_network_gb','R','steps','released','D_not_pre_late','A_all_turns']},'seed':'count','mean_mem':'mean','ttft_p99':'median'}).rename(columns={'seed':'jobs'}).reset_index()
    a['exit_pct']=100*a.onsite/a.exposed_exits
    a['cond']=100*a.D/a.E
    a['D10']=10000*a.D/a.N;a['A10']=10000*a.A/a.N
    return a
def show(a):
    print(a[['panel','method','N','D','A','E','exit_pct','gpu','charged_network_gb','steps']].round(2).to_string(index=False))
if __name__=='__main__':dev()

