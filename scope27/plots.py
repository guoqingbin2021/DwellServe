"""Two vector figures for the main paper. Input comes from summarize.py."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
mpl.rcParams.update({'font.size':8.3,'font.family':'DejaVu Sans','axes.linewidth':.6,'xtick.major.width':.6,
 'ytick.major.width':.6,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'axes.axisbelow':True,
 'xtick.major.size':2.4,'ytick.major.size':2.4,'axes.labelpad':2,'xtick.major.pad':2,'ytick.major.pad':2})
blue,orange,teal,rose,ink='#0072B2','#C65409','#007E71','#974671','#1F3447'
def finish(fig,folder,stem):
    fig.savefig(folder/(stem+'.pdf'),metadata={'Creator':'DwellServe','CreationDate':None,'ModDate':None})
    fig.savefig(folder/(stem+'.png'),dpi=230)
    plt.close(fig)
def chain(base,out):
    x=pd.read_csv(base/'failure_chain.csv').set_index(['policy','k'])
    d=x.loc[[('Joint',4),('Joint',8),('Load',4),('Load',8)]]
    fig,(a,b)=plt.subplots(1,2,figsize=(7.16,2.20),gridspec_kw={'width_ratios':[1.05,1]})
    fig.subplots_adjust(left=.117,right=.98,top=.835,bottom=.285,wspace=.52)
    a.set_title('(a) All generation losses',fontsize=9,pad=5)
    y=np.array([3.3,2.3,1,0])
    denom=d[['timely','missing','no_slack','with_ack']].sum(axis=1).values
    cum=np.zeros(4)
    patches=[]
    for vals,label,color in [(d.timely,'Timely',blue),(d.released,'Released',orange),
       (d.missing-d.released,'Other absent','#EDB979'),(d.with_ack,'Present, late',teal),
       (d.no_slack,'No slack','#8A95A0')]:
        p=100*vals.to_numpy()/denom
        a.barh(y,p,.73,left=cum,color=color,edgecolor='white',lw=.5)
        for pos,lo,v,n in zip(y,cum,p,vals):
            if label=='Timely' or (label=='Released' and v>15):
                a.text(lo+v/2,pos,f'{v:.1f}',color='white',ha='center',va='center',fontsize=8)
        cum+=p
        patches.append(Patch(color=color,label=label))
    assert np.allclose(cum,100)
    a.set_yticks(y,['Joint ½×','Joint 1×','Load ½×','Load 1×'])
    a.set(xlim=(0,100),xticks=range(0,101,20),xlabel='Share of events (%)')
    fig.legend(handles=patches,loc='lower center',bbox_to_anchor=(.5,-.012),frameon=False,ncol=5,
               handlelength=1.05,columnspacing=1.25,handletextpad=.45,fontsize=8)
    b.set_title('(b) Released at full load',fontsize=9,pad=5)
    stages=['released','live','space','time','storage']
    y=np.arange(5)[::-1]
    for policy,color,dy in [('Joint',ink,.18),('Load',rose,-.18)]:
        v=x.loc[(policy,8),stages].values
        b.barh(y+dy,v,.32,color=color,label=policy)
        for i,w in zip(y,v):b.text(w+4,i+dy,str(w),va='center',color=ink,fontsize=7.5)
    b.set_yticks(y,['Released','Live','Room','Timing','Fits'])
    b.set(xlim=(0,278),xticks=range(0,251,50),xlabel='Events passing each check')
    b.grid(axis='x',lw=.42,c='#D6DCE3')
    b.legend(frameon=False,loc='lower right',fontsize=7.8,handlelength=1,borderaxespad=.1)
    finish(fig,out,'retention')
def local(base,out):
    fig,(a,b,c)=plt.subplots(1,3,figsize=(7.18,2.20),gridspec_kw={'width_ratios':[1,1,1.1]})
    fig.subplots_adjust(left=.066,right=.99,top=.85,bottom=.235,wspace=.36)
    v=pd.read_csv(base/'constant_work.csv')
    x=np.arange(3)
    for n,color in [(1,blue),(2,orange)]:
        z=v.loc[v.streams==n]
        for measure,pos in [('isolated',-.2),('added',.2)]:
            a.bar(x+pos+(n-1.5)*.173,z[measure],width=.165,facecolor='white' if pos<0 else color,
                  edgecolor=color,lw=.75,hatch='////' if pos<0 else None)
    a.set(ylim=(0,2.08),xticks=x,xticklabels=['2,108','4,216','8,308'],xlabel='Positions rebuilt',ylabel='GPU time (s)')
    a.legend(handles=[Patch(facecolor='white',edgecolor=ink,label='Isolated',hatch='////'),Patch(color=ink,label='Added')],loc='upper left',frameon=False,fontsize=7.6,borderpad=.1,handlelength=1.4)
    p=pd.read_csv(base/'foreground_episodes.csv')
    p=p[p.window=='all'].pivot(index=['episode','age'],columns='mode',values='pause_ms').reset_index()
    b.axvline(1,color='#697D89',lw=.8,ls='--')
    b.axhline(1,color='#697D89',lw=.8,ls='--')
    b.plot([0,3],[0,3],color='#A0ACB5',lw=.7,ls=':')
    for age,color,shape in [(16,orange,'o'),(64,blue,'^'),(192,teal,'s')]:
        z=p[p.age==age]
        b.scatter(z.cold/1000,z.warm/1000,c=color,marker=shape,s=17,edgecolor='white',linewidth=.4,label=str(age))
    m=max(p.cold.max(),p.warm.max())/1000+.16
    b.set(xlim=(0,m),ylim=(0,m),xticks=np.arange(0,m,1),yticks=np.arange(0,m,1),xlabel='Cold pause (s)',ylabel='Warm pause (s)')
    b.legend(frameon=False,loc='upper left',fontsize=7.4,borderpad=.05,handlelength=1,handletextpad=.2,labelspacing=.2)
    f=pd.read_csv(base/'foreground_medians.csv').set_index(['mode','window'])
    for mode,color,dx in [('cold',orange,-.18),('warm',blue,.18)]:
        values=[f.loc[(mode,t),q]for t in ['pre','all'] for q in ['p50_ms','p95_ms','p99_ms']]
        c.bar(np.arange(6)+dx,values,.34,color=color,label=mode.title())
    c.axvline(2.5,ls='--',c='#85949B',lw=.8)
    c.set(xticks=np.arange(6),xticklabels=['50','95','99']*2,ylim=(0,280),ylabel='Token gap (ms)',xlabel='Pre-cut       Full run')
    c.legend(loc='upper left',frameon=False,borderpad=.1,fontsize=7.6,handlelength=1)
    for ax,t in zip((a,b,c),['(a) Fixed work','(b) 36 terminations','(c) Foreground tails']):
        ax.set_title(t,fontsize=9,pad=5)
        ax.grid(axis='y',lw=.45,c='#D6DCE3')
        ax.tick_params(labelsize=7.6)
    finish(fig,out,'terminations')
def contrasts(base,out):
    root=Path(__file__).resolve().parent.parent
    old=root if (root/'derived').exists() else root/'freeze27/github'
    t=pd.read_csv(old/'derived/intervals.csv')
    z=pd.read_csv(base/'intervals.csv')
    v=z[z.base.str.endswith('-off')].rename(columns={'policy':'arm','base':'ref','diff':'estimate','lo99':'lo','hi99':'hi'})
    tab=pd.concat([t,v],ignore_index=True)
    J,L='keep_joint_marg','both_load_marg'
    fig,axs=plt.subplots(1,2,figsize=(7.08,2.44),sharey=True)
    fig.subplots_adjust(left=.224,right=.979,wspace=.13,top=.85,bottom=.21)
    categories=[(J,L,'Load'),(J,'jointsolid_joint_marg','Full'),(J,'jointmenu_joint_marg','Menu'),
               (J,'lease_joint_marg','Prior'),(J,'hazard','Standalone'),(J,'keep_joint_gross','Joint (gross)'),
                ('Joint','Joint-off','Joint vs. off'),('Load','Load-off','Load vs. off')]
    for i,(ax,metric) in enumerate(zip(axs,('G','Arate'))):
        ax.axhspan(5.5,7.5,color='#F0F4F8',lw=0)
        ax.axvline(0,color='#535C62',lw=.8)
        for slot,(a,b,lbl) in enumerate(categories):
            for k,o,clr,marker in [(4,-.14,blue,'o'),(8,.14,orange,'D')]:
                s=tab[(tab.arm==a)&(tab.ref==b)&(tab.metric==metric)&(tab.k==k)].iloc[0]
                ax.plot([s.lo,s.hi],[slot+o]*2,color=clr,lw=1)
                ax.plot(s.estimate,slot+o,color=clr,marker=marker,ms=4,mec='white',mew=.4)
        ax.set_yticks(range(len(categories)),[r[-1] for r in categories])
        ax.set_ylim(len(categories)-.52,-.52)
        ax.set_xlabel(('Generation recovery' if not i else 'All-cause miss rate')+' (pp)',fontsize=8.5)
        ax.grid(axis='y',lw=.55,color='#DFE5E7')
        ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
    fig.legend([Line2D([0],[0],color=c,marker=m,lw=1,ms=4)for c,m in [(blue,'o'),(orange,'D')]],
               ['Half load','Full load'],ncol=2,loc='upper center',frameon=False,borderaxespad=0)
    finish(fig,out,'effects')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path(__file__).resolve().parent/'tables')
    p.add_argument('--out',type=Path,required=True)
    opts=p.parse_args();opts.out.mkdir(exist_ok=True,parents=True)
    chain(opts.data,opts.out);local(opts.data,opts.out);contrasts(opts.data,opts.out)
