"""Render the two panels from the aggregate tables. PDF and larger PNG previews."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent
def rows(f):
    with (P/(f+'.csv')).open(encoding='utf8')as stream:return list(csv.DictReader(stream))
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.titleweight':'bold','axes.titlelocation':'left','axes.labelcolor':'#162C3B','text.color':'#162C3B','xtick.color':'#334555','ytick.color':'#334555','xtick.major.size':2.0,'ytick.major.size':0})
teal='#006E72';rust='#AF4219';blue='#1A4872';grey='#8799A5'
def save(f,n):
    for fmt in ('pdf','png'):
        f.savefig(P/(n+'.'+fmt),dpi=240,metadata={'CreationDate':None} if fmt=='pdf' else None)
    plt.close(f)
def frontier():
    r=rows('cost_measured')
    f,axes=plt.subplots(1,2,figsize=(7.05,2.28),sharey=True)
    for ax,metric,label in zip(axes,['gpu','network'],['Protection and recovery (GPU h)','Charged traffic (TB)']):
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#d9e1e6',lw=.7)
        for ph,ls,mark in [('legacy','-','o'),('transfer','--','s')]:
            for arm,c in [('keep',rust),('spread',teal)]:
                v=[q for q in r if q['arm']==arm and q['phase']==ph]
                ax.plot([float(q[metric])/(1000 if metric=='network'else 1)for q in v],[float(q['T'])for q in v],color=c,ls=ls,marker=mark,ms=4,mew=.65,mec='white',lw=1.4)
        ax.set_xlabel(label);ax.set_ylim(-.3,10.5);ax.set_yticks(range(0,11,2))
    axes[0].set_ylabel('Timely per exit (%)')
    handles=[Line2D([0],[0],color=c,ls=ls,marker=mark,ms=4,label=label)for label,c,ls,mark in [('Keep, H1',rust,'-','o'),('Retire, H1',teal,'-','o'),('Keep, H2',rust,'--','s'),('Retire, H2',teal,'--','s')]]
    f.legend(handles=handles,frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.52,1.015),handletextpad=.45,columnspacing=1.6)
    f.subplots_adjust(left=.08,right=.982,bottom=.225,top=.823,wspace=.115)
    save(f,'resource')
def forest():
    v=rows('intervals')
    f,axes=plt.subplots(1,3,figsize=(7.05,1.90))
    for ax,metric,label,limit,step in zip(axes,['T_pp','D10k','A10k'],['Timely per exit (pp)','Affected / 10,000','All causes / 10,000'],[4,32,34],[2,15,15]):
        ax.axvline(0,color='#8497A2',lw=1,ls=':')
        ax.set_title(label,pad=6,fontsize=9)
        ax.set_ylim(-.5,3.5);ax.set_xlim(-limit,limit);ax.set_xticks([i*step for i in range(-2,3)])
        ix=0
        for ph in ('issues','calendar'):
            for group in ('date','week'):
                r=next(x for x in v if (x['metric'],x['panel'],x['group'])==(metric,ph,group))
                y=3-ix;c=teal if group=='date' else blue
                ax.plot([float(r['low']),float(r['high'])],[y,y],color=c,lw=1.65)
                ax.plot(float(r['estimate']),y,marker='o' if group=='date' else 's',mec=c,mfc=c if group=='date'else 'white',ms=4.8)
                ix+=1
        ax.set_yticks([3,2,1,0],['Tasks, day','Tasks, week','Dates, day','Dates, week'] if ax==axes[0]else ['']*4)
        ax.tick_params(axis='x',labelsize=8)
        ax.axhline(1.5,color='#e4e9ed',lw=.7)
    f.subplots_adjust(left=.146,right=.982,bottom=.174,top=.817,wspace=.225)
    save(f,'interval')
if __name__=='__main__':frontier();forest()
