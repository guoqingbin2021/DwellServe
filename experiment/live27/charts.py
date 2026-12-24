"""Vector figures for the hardware supplement from the audited tables only."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from plan import R
BLUE='#0272B4';RED='#CA5705';GRAY='#576A78';TEAL='#00876A'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.6,'axes.titlesize':9.3,
     'axes.titlepad':5.5,'axes.labelsize':8.6,'xtick.labelsize':8,'ytick.labelsize':8,
     'xtick.major.size':2.8,'ytick.major.size':2.8,'xtick.major.width':.65,'ytick.major.width':.65,
     'axes.linewidth':.7,'axes.edgecolor':'#566570','axes.spines.top':False,
     'axes.spines.right':False,'axes.axisbelow':True,'legend.frameon':False,'pdf.fonttype':42,
     'text.color':'#152731','axes.labelcolor':'#152731'})
def export(f,out,tag):
    f.savefig(out/f'{tag}.pdf',metadata={'Creator':'DwellServe','CreationDate':None,'ModDate':None})
    f.savefig(out/f'{tag}.png',dpi=300,facecolor='white')
    plt.close(f)
def matrix(df,out):
    fig,aa=plt.subplots(2,2,figsize=(7.35,4.82),sharex=True,sharey=True)
    fig.subplots_adjust(left=.083,right=.982,top=.85,bottom=.185,wspace=.12,hspace=.45)
    xx=np.arange(9);ymax=max(3.05,np.ceil(2*df.pause.max())/2+.08)
    for i,phase in enumerate(['cal','test']):
        for b in [1,2]:
            ax=aa[i,b-1]
            frame=df[(df.phase==phase)&(df.b==b)]
            a=frame[frame.kind=='warm'].sort_values('pair')
            c=frame[frame.kind=='cold'].sort_values('pair')
            if not len(a):continue
            assert len(a)==len(c)==9
            ax.axhline(1,color='#222C32',lw=.95,ls=(0,(4,2.4)),zorder=0)
            ax.axvspan(2.5,5.5,color='#F0F4F7',zorder=-2)
            ax.grid(axis='y',color='#D6E0E4',lw=.55)
            ax.vlines(xx,np.minimum(c.pause.to_numpy(),a.pause.to_numpy()),np.maximum(c.pause.to_numpy(),a.pause.to_numpy()),color='#9FAFB8',linewidth=1.2)
            ax.scatter(xx,c.pause,marker='s',s=25,facecolor='white',edgecolor=RED,lw=1.15,zorder=3)
            ax.scatter(xx,a.pause,marker='o',s=17,facecolor=BLUE,edgecolor='white',lw=.35,zorder=4)
            ax.set_xticks(xx,[16,64,192]*3)
            ax.set_xlim(-.5,8.5);ax.set_ylim(0,ymax)
            ax.set_yticks(np.arange(0,ymax,.5)) if ymax<3.55 else ax.set_yticks(np.arange(0,ymax,1))
            ax.set_title(('Calibration' if not i else 'Held repeat')+'  /  '+str(b)+' foreground '+('stream'if b==1 else 'streams'),loc='left')
            if b==1:ax.set_ylabel('Total pause (s)')
            if i:
                for k,label in zip([1,4,7],['2,688','5,632','8,320']):
                    ax.text(k,-.222,label,transform=ax.get_xaxis_transform(),ha='center',va='top',size=8.2,color=GRAY)
    fig.legend([Line2D([0],[0],marker='o',color=BLUE,linestyle='',ms=5.5),
                Line2D([0],[0],marker='s',color=RED,mfc='white',linestyle='',ms=5.5),
                Line2D([0],[0],lw=1,dashes=[4,2.4],color='#222C32')],
               ['Live preparation','Cold rebuild','1 s pause budget'],loc='upper center',ncol=3,bbox_to_anchor=(.51,.999))
    fig.text(.52,.019,'Generated tokens at exit (upper row) and context positions (lower row)',ha='center',size=8.3)
    export(fig,out,'live-pairs')
def diagnostic(df,costs,out):
    fig,aa=plt.subplots(1,3,figsize=(7.6,2.70))
    fig.subplots_adjust(left=.072,right=.986,bottom=.22,top=.777,wspace=.36)
    t=df[df.phase=='test']
    top=np.ceil(max(t.pause.max(),t.raw_ready.max(),t.fit_ready.max())*2)*.5+.1
    for j,key in enumerate(['raw_ready','fit_ready']):
        ax=aa[j]
        ax.plot([0,top],[0,top],color='#758592',dashes=[4,3],lw=.85)
        for name,col,marker in [('warm',BLUE,'o'),('cold',RED,'s')]:
            d=t[t.kind==name]
            ax.scatter(d.pause,d[key],c=col,s=20,marker=marker,ec='white',lw=.4,alpha=.88,zorder=3)
        ax.set_xlim(0,top);ax.set_ylim(0,top)
        ax.set_title(['Frozen rates','Calibrated rates'][j])
        ax.set_xlabel('Observed pause (s)')
        if not j:ax.set_ylabel('Predicted pause (s)')
    ax=aa[2]
    c=costs[costs.phase=='test']
    hi=max(16,1.1*max(c.mean_ms.max(),c.quote_ms.max()))
    lo=min(0,c.mean_ms.min()-1)
    ax.plot([lo,hi],[lo,hi],color='#758592',dashes=[4,3],lw=.85)
    ax.scatter(c.quote_ms,c.mean_ms,c=TEAL,s=24,marker='D',edgecolor='white',lw=.4)
    ax.set_xlim(lo,hi);ax.set_ylim(lo,hi);ax.set_title('Mixed-step overhead')
    ax.set_xlabel('Quoted (ms)');ax.set_ylabel('Measured (ms)')
    for ax in aa:ax.grid(color='#D6E0E4',lw=.55)
    fig.legend([Line2D([0],[0],marker=m,color=c,linestyle='',ms=5)for m,c in [('o',BLUE),('s',RED),('D',TEAL)]],
               ['Live preparation','Cold rebuild','Mean per paired step'],loc='upper center',ncol=3,bbox_to_anchor=(.51,1.014))
    export(fig,out,'timing')
def survival(d,out):
    fig,aa=plt.subplots(1,2,figsize=(7.35,2.98),sharey=True)
    fig.subplots_adjust(left=.272,right=.975,top=.80,bottom=.18,wspace=.12)
    labels=['No confirmed prefix','Earlier paid copy absent','Receiver still available','Room and usable prefix','Replay fits, no queue','Also fits without eviction']
    for ax,k in zip(aa,[4,8]):
        d0=d[(d.k==k)&(d.status=='missing')]
        x=np.arange(len(labels))
        for policy,off,col in [('Joint',-.17,BLUE),('Load',.17,RED)]:
            z=d0[d0.policy==policy];s=z[z.at_loss=='paid_absent']
            counts=[len(z),len(s),s.old_live.sum(),s.at_risk_fit.sum(),s.timing.sum(),s.pin_fit.sum()]
            assert counts==sorted(counts,reverse=True)
            bars=ax.barh(x+off,counts,color=col,height=.295)
            ax.bar_label(bars,padding=2,fontsize=7.7)
        ax.set_yticks(x,labels)
        ax.set_ylim(len(labels)-.48,-.5)
        ax.set_title('Half offered load' if k==4 else 'Full offered load')
        ax.set_xlim(0,1.17*d0.groupby('policy').size().max())
        ax.set_xlabel('Late generation events')
        ax.grid(axis='x',color='#E2E9EE',lw=.5)
    fig.legend([Patch(facecolor=BLUE),Patch(facecolor=RED)],['Joint','Load'],loc='upper center',ncol=2,bbox_to_anchor=(.63,1.012))
    export(fig,out,'survival')
def main(q):
    df=pd.read_csv(q/'pairs.csv')
    matrix(df,q)
    if (q/'costs.csv').exists():diagnostic(df,pd.read_csv(q/'costs.csv'),q)
    if (q/'annotated.csv').exists():survival(pd.read_csv(q/'annotated.csv'),q)
if __name__=='__main__':main(R/sys.argv[1])
