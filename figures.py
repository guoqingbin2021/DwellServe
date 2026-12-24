"""Build vector figures directly from the audited tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent
mpl.rcParams.update({'font.size':8.5,'font.family':'DejaVu Sans','axes.linewidth':.6,'xtick.major.width':.6,
 'ytick.major.width':.6,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'axes.axisbelow':True,
 'xtick.major.size':2.4,'ytick.major.size':2.4,'axes.labelpad':2,'xtick.major.pad':2,'ytick.major.pad':2})
blue,orange,teal,rose='#0072B2','#CC5500','#008572','#A14B78'
J,L='keep_joint_marg','both_load_marg'
meta={'Creator':'DwellServe','CreationDate':None,'ModDate':None}
def device(hw,out):
    fig,axes=plt.subplots(1,4,figsize=(7.08,1.92))
    fig.subplots_adjust(left=.089,bottom=.31,right=.995,top=.85,wspace=.2)
    fig3=plt.figure(figsize=(8.5,3.6))
    fig3.subplots_adjust(left=.03,bottom=.09,right=.94,top=.92,wspace=.12)
    for i,(kind,b) in enumerate([('warm',1),('warm',2),('cold',1),('cold',2)]):
        ax=axes[i];cold=kind=='cold'
        m=hw[hw.b==b].pivot(index='prefix',columns='gap',values='external.'+kind)*1000
        c=orange if cold else blue
        cmap=LinearSegmentedColormap.from_list(kind,['#FDFCF7',c])
        v=2350 if cold else 480
        ax.imshow(m,aspect='auto',cmap=cmap,vmin=0,vmax=v)
        ax.set_xticks(range(3),m.columns,fontsize=7.5)
        if not i:ax.set_yticks(range(3),m.index);ax.set_ylabel('Prefix')
        else:ax.set_yticks([])
        for (r,col),ms in np.ndenumerate(m.values):
            ax.text(col,r,f'{ms:.0f}',ha='center',va='center',color='white' if ms>.66*v else '#102739',size=8.1)
        ax.set_title(('Cold' if cold else 'Warm')+f', b = {b}',fontsize=8.6,pad=4)
        for spine in ax.spines.values():spine.set_visible(False)
        if b==1:
            a=fig3.add_subplot(1,2,1+int(cold),projection='3d')
            X,Y=np.meshgrid(m.columns,m.index)
            a.plot_surface(X,Y,m.values,cmap=cmap,linewidth=.6,edgecolor='#455667',antialiased=True,vmin=0,vmax=v,alpha=.88)
            a.scatter(X,Y,m.values,c='#172C3C',s=15,depthshade=False)
            a.set_xlabel('Suffix (positions)',labelpad=3)
            a.set_ylabel('Prefix (positions)',labelpad=3)
            a.set_zlabel('Cut to token (ms)',labelpad=3)
            a.set_xticks(m.columns);a.set_yticks(m.index)
            a.set_zlim(0,2400)
            a.tick_params(pad=0)
            a.view_init(elev=26,azim=-55)
            a.set_title(('Cold rebuild' if cold else 'Acknowledged prefix')+', b = 1',pad=0)
    fig.text(.54,.045,'Missing suffix (positions)',ha='center')
    fig.savefig(out/'device.pdf',metadata=meta)
    fig3.text(.5,.015,'Points are paired A40 measurements. Connecting faces are visual guides only.',ha='center')
    fig3.savefig(out/'surface.pdf',metadata=meta,bbox_inches='tight',pad_inches=.17)
    plt.close('all')
def contrasts(tab,out):
    fig,axs=plt.subplots(1,2,figsize=(7.08,2.25),sharey=True)
    fig.subplots_adjust(left=.188,right=.979,wspace=.13,top=.85,bottom=.21)
    categories=[(J,L,'Load'),(J,'jointsolid_joint_marg','Full'),(J,'jointmenu_joint_marg','Menu'),
               (J,'lease_joint_marg','Prior'),(J,'hazard','Standalone'),(J,'keep_joint_gross','Joint (gross)')]
    for i,(ax,metric) in enumerate(zip(axs,('G','Arate'))):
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
    fig.savefig(out/'contrasts.pdf',metadata=meta)
    plt.close(fig)
def costs(tab,out):
    fig,axes=plt.subplots(1,2,figsize=(7.08,1.82),sharex=True,sharey=True)
    fig.subplots_adjust(left=.088,right=.987,bottom=.28,top=.84,wspace=.09)
    for i,(ax,k) in enumerate(zip(axes,(4,8))):
        ss=tab[tab.k==k].set_index('arm').loc[[J,L,'jointsolid_joint_marg','jointmenu_joint_marg','keep_joint_gross','both_load_gross']]
        den=ss.sum(axis=1)
        base=np.zeros(6)
        for name,color in [('timely',teal),('with_prefix','#83BFDC'),('unconfirmed',orange),('no_slack','#493F62')]:
            counts=100*ss[name]/den
            ax.bar(range(6),counts,bottom=base,width=.72,color=color,ec='white',lw=.3)
            base+=counts
        ax.set_title('Half load' if k==4 else 'Full load',fontsize=8.5,pad=2)
        ax.set_xticks(range(6),['Joint','Load','Full','Menu','J-g','L-g'],fontsize=8)
        ax.set_ylim(0,100);ax.grid(axis='y',lw=.45,color='#DFE5E7')
        if not i:ax.set_ylabel('Event share (%)')
    fig.legend(['Timely','Late, prefix','Late, no prefix','No slack'],loc='lower center',ncol=4,frameon=False,fontsize=8,borderaxespad=0)
    fig.savefig(out/'losses.pdf',metadata=meta);plt.close(fig)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=P/'derived')
    parser.add_argument('--out',type=Path,default=P/'plots')
    a=parser.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    for f,n in [(device,'hardware'),(costs,'loss_breakdown'),(contrasts,'intervals')]:
        if (a.data/(n+'.csv')).exists():f(pd.read_csv(a.data/(n+'.csv')),a.out)
if __name__=='__main__':main()
