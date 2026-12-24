"""Paper task-bank figure and supplementary inspection plots. Run against the computed tables."""
from pathlib import Path
import pandas as pd,numpy as np, argparse
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.55,'xtick.major.width':.55,'ytick.major.width':.55,'pdf.fonttype':42,'ps.fonttype':42,
 'savefig.dpi':300,'svg.fonttype':'none','svg.hashsalt':'dwellserve'})
blue,teal,orange='#146398','#007F74','#C6531C'
def finish(f,s):
    f.savefig(out/(s+'.pdf'),metadata={'Creator':'Matplotlib','CreationDate':None})
    f.savefig(out/(s+'.png'))
    f.savefig(out/(s+'.svg'),metadata={'Date':None})
    plt.close(f)
def matrix():
    d=pd.read_csv(data/'totals.csv').query("panel=='issues'")
    assert len(d)==21
    f,axes=plt.subplots(1,4,figsize=(7,1.70))
    f.subplots_adjust(left=.124,right=.995,bottom=.133,top=.851,wspace=.097)
    order=['Joint','Risk','Short','Boundary','Load','Joint-off','Load-off']
    cmap=LinearSegmentedColormap.from_list('heat',['#ad4627','#edaf72','#fff6df','#9ad0c9','#12605a'])
    for i,(name,title) in enumerate([('G','(a)  G (%)'),('T','(b)  T (%)'),('Drate','(c)  D / N (%)'),('Arate','(d)  A / N (%)')]):
        ax=axes[i]
        x=d.pivot(index='policy',columns='k',values=name).loc[order,[4,6,8]].to_numpy()
        norm=Normalize(x.min(),x.max())
        pal=cmap if i<2 else cmap.reversed()
        ax.imshow(x,aspect='auto',interpolation='none',cmap=pal,norm=norm)
        for (j,k),v in np.ndenumerate(x):
            r,g,b,_=pal(norm(v))
            textcolor='white' if .2126*r+.7152*g+.0722*b<.49 else '#112333'
            ax.text(k,j,format(v,'.2f'if i==2 else '.1f'),ha='center',va='center',color=textcolor,fontsize=7.55)
        ax.set_xticks([0,1,2],['50%','75%','100%'])
        ax.set_yticks(range(7),order if i==0 else [])
        ax.tick_params(length=0,pad=2,labelsize=7.55)
        ax.set_title(title,fontsize=8.3,pad=4)
        for s in ax.spines.values():s.set_visible(False)
        for u in [3.5,4.5]:ax.axhline(u,color='white',lw=.8)
        for u in [.5,1.5]:ax.axvline(u,color='white',lw=.45)
    finish(f,'bank')
def caps():
    d=pd.read_csv(data/'totals.csv').query("panel=='capped'")
    f,axes=plt.subplots(1,2,figsize=(6.9,2.35),sharey=True)
    f.subplots_adjust(left=.092,right=.98,bottom=.224,top=.765,wspace=.165)
    handles=[]
    for ax,k in zip(axes,[4,8]):
        for a,c,m in [('Joint',blue,'o'),('Load',orange,'s')]:
            for suffix in ('','-off'):
                w=d[(d.k==k)&(d.policy==a+suffix)].sort_values('run')
                x=w.run.to_numpy();y=w.G.to_numpy()
                h=ax.plot(x,y,marker=m,mfc=c if not suffix else 'white',ls='--'if suffix else '-',color=c,ms=5,lw=1.25,label=a+suffix)
                if k==4:handles+=h
        ax.set(xlim=(1.1,2.1),ylim=(0,53),xticks=[1.2,2.0],xlabel='Modeled dispatch (s / arrival)')
        ax.set_title(f'{k*12.5:.0f}% offered load',size=8.6);ax.grid(axis='y',lw=.5,color='#d2dce0')
    axes[0].set_ylabel('Timely generation recovery (%)')
    f.legend(handles=handles,ncol=4,loc='upper center',frameon=False)
    finish(f,'budgets')
def service():
    d=pd.read_csv(data/'snapshots.csv').query('admits==1')
    f,axes=plt.subplots(1,2,figsize=(6.7,2.95),sharex=True,sharey=True)
    f.subplots_adjust(left=.1,right=.985,bottom=.17,top=.76,wspace=.12)
    for ax,tag in zip(axes,['Joint','Load']):
        w=d[d.policy==tag]
        mx=1.045*max(d.estimate.max(),d.observed.max());ax.plot([0,mx],[0,mx],lw=.85,color='#434b5b',ls='--')
        for b,col,m in zip([0,1,2],[blue,orange,teal],['o','s','^']):
            a=w[w.streams==b]
            ax.scatter(a.estimate,a.observed,c=col,edgecolors='white',marker=m,s=18,lw=.36,alpha=.85,label='1 foreground stream' if b==1 else f'{b} foreground streams')
        ax.set(xlim=(0,mx),ylim=(0,mx),xlabel='Estimated service (s)')
        ax.set_title(f'{tag}  (n = {len(w)})',fontsize=9)
        ax.grid(lw=.38,color='#d4dde3');ax.set_axisbelow(True)
    axes[0].set_ylabel('Measured service (s)')
    f.legend(*axes[0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=3)
    finish(f,'residual')
def exits():
    f,axes=plt.subplots(2,2,figsize=(7,4.9))
    f.subplots_adjust(left=.09,right=.985,bottom=.112,top=.869,wspace=.225,hspace=.36)
    modes=['cold','serial','mixed']
    for r,host in enumerate(['a40','a10']):
        d=pd.read_csv(data/(host+'_episodes.csv'))
        for j,(col,label)in enumerate([('pause','Pause (s)'),('pre_p99','Foreground p99 gap (ms)')]):
            ax=axes[r,j]
            for mode,co,m in zip(modes,['#545f70',orange,blue],['^','s','o']):
                a=d.query('mode==@mode').sort_values('shape')
                ax.plot(a['shape']+1,a[col],color=co,lw=.9,marker=m,ms=3.5,label='Separate' if mode=='serial' else mode.title())
            if col=='pause':ax.axhline(1,color='#707b82',lw=.9,ls='--')
            ax.set(ylabel=label,xticks=[1,3,6,9,12,15,18],xlim=(.5,18.5))
            ax.set_title(['Local A40 pair','Two A10 hosts'][r],fontsize=8.7)
            if r:ax.set_xlabel('Condition index')
            ax.grid(lw=.42,alpha=.3)
    f.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=3)
    finish(f,'conditions')
if __name__=='__main__':
    op=argparse.ArgumentParser();op.add_argument('--data',type=Path,required=True);op.add_argument('--out',type=Path,required=True)
    op.add_argument('--panel',action='store_true')
    opt=op.parse_args();data=opt.data;out=opt.out;out.mkdir(exist_ok=True,parents=True)
    matrix();caps()
    if not opt.panel:service();exits()
