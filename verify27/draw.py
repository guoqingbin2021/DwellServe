"""Additional offline figures. One marker per matched condition or date-block contrast."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd,numpy as np
import json,sys,hashlib
Q=Path(__file__).resolve().parent
src=Q/'tables'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
    'axes.labelcolor':'#192e43','axes.edgecolor':'#546572','axes.axisbelow':True,'axes.titlelocation':'left',
    'axes.titleweight':'semibold','axes.titlesize':10,'xtick.color':'#1c3349','ytick.color':'#1c3349',
    'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'ds27','axes.linewidth':.72})
blue='#00689d';orange='#b74b00';teal='#007766';ink='#122d42';light='#dae3e9'
def data(n):return pd.read_csv(src/(n+'.csv'))
def three():
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.55))
    fig.subplots_adjust(left=.074,right=.985,top=.84,bottom=.26,wspace=.36)
    for ax in axes:ax.grid(axis='y',color=light,lw=.55)
    return fig,axes
def finish(fig,name,folder,files):
    folder.mkdir(exist_ok=True)
    for ext in ('png','pdf','svg'):
        fig.savefig(folder/(name+'.'+ext),dpi=260,metadata={'Creator':'Matplotlib','CreationDate':None}if ext=='pdf'else {'Date':None}if ext=='svg'else {})
    plt.close(fig)
    return dict(panel=name,inches=[11.5,3.55],dpi_png=260,matplotlib=mpl.__version__,source={k:hashlib.sha256((src/(k+'.csv')).read_bytes()).hexdigest()for k in files})
def loadfig(folder):
    v=data('intervals')
    fig,axes=three()
    for ax,m,title,y in zip(axes,['G','B10k','A10k'],['(a)  Timely recovery','(b)  Late generation losses','(c)  Any late call'],['Change in G (points)','Change in B per 10,000','Change in A per 10,000']):
        ax.axhline(0,color=ink,lw=.9)
        for arm,c,mk,off in [('Joint',blue,'o',-.11),('Load',orange,'s',.11)]:
            q=v[(v.arm==arm)&(v.ref==arm+'-off')&(v.metric==m)].sort_values('k')
            assert q.k.tolist()==[1,3,4,5,6,8]
            ax.errorbar(q.k+off,q.change,yerr=[q.change-q.lo,q.hi-q.change],fmt=mk,color=c,ms=4.8,lw=1.1,capsize=2,label=arm)
        ax.set_title(title);ax.set_xticks([1,3,4,5,6,8],['12.5','37.5','50','62.5','75','100'])
        ax.set(xlabel='Offered load (%)',ylabel=y,xlim=(.45,8.55))
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower left',ncol=2,bbox_to_anchor=(.058,-.003),frameon=False)
    fig.text(.31,.045,'Mixed enabled minus disabled   /   99% pointwise intervals   /   37 paired dates   /   2 s per arrival',fontsize=9,color=ink)
    return finish(fig,'loads',folder,['intervals'])
def widthfig(folder):
    d=data('steady');v=data('width')
    fig,(a,b,c)=three()
    labels=['128','256','512','1,024','M124'];modes=['s128','s256','s512','s1024','mixed']
    for ix,m in enumerate(modes):
        kind=teal if m=='mixed'else blue
        for ax,vs in [(a,d[d['mode']==m].extra_s),(b,v[v['mode']==m].pre_p99)]:
            x=ix+np.linspace(-.14,.14,len(vs))
            ax.scatter(x,vs,color=kind,marker='o'if m!='mixed'else 'D',s=15,linewidth=.3,edgecolor='white',zorder=3)
            ax.plot([ix-.27,ix+.27],[np.median(vs)]*2,color=ink,lw=1.6,zorder=5)
    q=v.groupby('mode')[['timely','joint_pass']].sum().loc[modes]
    k=np.arange(5)
    for offset,y,color,hatch,label in [(-.18,'timely',blue,'','On time'),(.18,'joint_pass',orange,'///','Both')]:
        r=c.bar(k+offset,q[y],width=.36,color=color,label=label,hatch=hatch,edgecolor='white',linewidth=.35)
        c.bar_label(r,padding=2,fontsize=8)
    for ax in (a,b,c):ax.set_xticks(k,labels);ax.set_xlim(-.56,4.56)
    a.set_title('(a)  Fixed work, 12 blocks');a.set_ylabel('Extra wall time (s)')
    b.set_title('(b)  Process exit, 18 cases');b.set_ylabel('Foreground p99 gap (ms)')
    b.axhline(100,lw=1.1,ls='--',color=orange)
    c.set_title('(c)  Recovery and foreground');c.set_ylabel('Cases out of 18');c.set_ylim(0,18.9);c.set_yticks(range(0,19,3))
    c.legend(loc='upper center',frameon=False,ncol=2,fontsize=8)
    fig.text(.074,.114,'Columns show separate chunk widths and mixed steps (M124). Black marks give medians. Each dot is one observation.',color=ink)
    fig.text(.074,.056,'On time requires a correct continuation within 1 s. Both also requires a pre-recovery foreground p99 gap of at most 100 ms.',color=ink)
    return finish(fig,'widths',folder,['steady','width'])
def residents(folder):
    v=data('controller')
    fig,axes=three()
    labels=['J off','J','L off','L'];order=['Joint-off','Joint','Load-off','Load']
    for ax,field,title,ylab in zip(axes,['sb_completed','pre_tokens_s','p99'],['(a)  Completed standby work','(b)  Foreground throughput','(c)  Foreground gap'],['Positions per run','Tokens/s before exit','Pre-exit p99 (ms)']):
        for ix,m in enumerate(order):
            for o,k,col,mk in [(-.13,0,orange,'s'),(.13,1,blue,'o')]:
                values=v[(v.arm==m)&(v.device==k)].sort_values('case')[field]
                assert len(values)==6
                ax.scatter(ix+o+np.linspace(-.087,.087,6),values,s=21,marker=mk,color=col,edgecolor='white',linewidth=.35,zorder=3)
        ax.set_xticks(range(4),labels)
        ax.set_xlim(-.44,3.44);ax.set_ylim(bottom=0);ax.set_title(title);ax.set_ylabel(ylab)
    h=[Line2D([0],[0],color=c,marker=mk,ls='',ms=6,label=lab) for lab,c,mk in [('Modeled',orange,'s'),('Three A40s',blue,'o')]]
    fig.legend(handles=h,loc='lower left',ncol=2,bbox_to_anchor=(.06,.036),frameon=False)
    fig.text(.35,.082,'J = Joint    /    L = Load    /    off disables mixed work    /    six cases per policy',color=ink)
    return finish(fig,'controller',folder,['controller'])
if __name__=='__main__':
    folder=Q/(sys.argv[1]if len(sys.argv)>1 else 'redrawn')
    panels=[f(folder)for f in [loadfig,widthfig,residents]]
    (folder/'sources.json').write_text(json.dumps(panels,indent=1)+'\n')
