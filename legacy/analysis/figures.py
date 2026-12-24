"""Rebuild manuscript plots and evidence figures from recorded results. No inference."""
from pathlib import Path
import csv,json,collections,statistics,math
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
P=Path(__file__).resolve().parent
R=P.parent
def read(p):
    with (R/p).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def jsonl(p):return [json.loads(q)for q in (R/p).read_bytes().splitlines()]
def write(p,rows):
    with p.open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def setup():
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.6,'font.weight':'normal','axes.linewidth':.64,'axes.edgecolor':'#33383c','xtick.direction':'out','ytick.direction':'out','xtick.major.size':2.4,'ytick.major.size':2.4,'xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.pad':2.2,'ytick.major.pad':2.2,'xtick.labelsize':7.6,'ytick.labelsize':7.6,'axes.labelsize':8,'axes.labelpad':2.3,'axes.axisbelow':True,'axes.grid':True,'grid.color':'#DADDE2','grid.linestyle':'-','grid.linewidth':.45,'axes.formatter.useoffset':False,'legend.fontsize':7.8,'lines.linewidth':1.3,'lines.markersize':4.5,'legend.frameon':False,'axes.unicode_minus':True,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'DwellServe'})
setup()
blue='#0877AD';amber='#D98E03';teal='#00896E';red='#C9541A';purple='#7352A0'
ink='#223040'
def save(fig,name,where=P):
    where.mkdir(parents=True,exist_ok=True)
    for ext,meta in [('pdf',{'CreationDate':None}),('png',{}),('svg',{'Date':None})]:
        fig.savefig(where/(name+'.'+ext),dpi=235,metadata=meta)
    plt.close(fig)
def topkey(f,h,ncol):
    f.legend(handles=h,loc='upper center',ncol=ncol,bbox_to_anchor=(.523,1.006),columnspacing=1.53,handlelength=2.2,handletextpad=.5)
def sweep():
    v=read('evidence/resources.csv')
    f,axs=plt.subplots(1,3,figsize=(7.05,2.23))
    f.subplots_adjust(left=.076,right=.985,bottom=.189,top=.836,wspace=.36)
    x=[5,10,20,30]
    refs=[('rank.old','Risk, base',blue,'o','--'),('rank.only','Risk, retire',teal,'^','-'),('spread.old','Load, base',amber,'s','--'),('spread.only','Load, retire',red,'D','-')]
    for i,(ax,k,label) in enumerate(zip(axs,['D10','A10','exit_pct'],['Affected / 10,000','All misses / 10,000','Timely per exit (%)'])):
        h=[]
        for a,l,c,m,ls in refs:
            y=[float(next(r[k]for r in v if r['method']==a and r['grid']=='m%02d'%q))for q in x]
            h.append(ax.plot(x,y,c=c,marker=m,mew=.88,ls=ls,mfc='white'if ls=='--'else c,ms=4.1,label=l)[0])
        ax.set_xticks(x);ax.set_xlim(3,32)
        ax.set_xlabel('('+chr(97+i)+')  Standby memory (%)');ax.set_ylabel(label);ax.margins(y=.12)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
    topkey(f,h,4)
    return f
def frontier():
    v=read('analysis/cost_measured.csv')
    f,axs=plt.subplots(1,2,figsize=(7.05,2.14),sharey=True)
    f.subplots_adjust(left=.069,right=.982,bottom=.204,top=.833,wspace=.142)
    for i,(ax,k,desc)in enumerate(zip(axs,['gpu','network'],['(a)  Protection and recovery (GPU h)','(b)  Charged traffic (TB)'])):
        h=[]
        for a,ph,c,m,ls in [('keep','legacy',blue,'o','--'),('spread','legacy',red,'s','-'),('keep','transfer',teal,'^','--'),('spread','transfer',purple,'D','-')]:
            r=sorted((q for q in v if q['phase']==ph and q['arm']==a),key=lambda x:int(x['percent']))
            title=('Keep'if a=='keep'else 'Retire')+(', H1'if ph=='legacy'else ', H2')
            h.append(ax.plot([float(q[k])/(1000 if i else 1)for q in r],[float(q['T'])for q in r],c=c,marker=m,ls=ls,mew=.9,ms=4.3,mfc='white'if a=='keep'else c,label=title)[0])
        ax.set_ylim(-.28,10.55);ax.set_yticks(range(0,11,2));ax.set_xlabel(desc)
    axs[0].set_ylabel('Timely per exit (%)')
    topkey(f,h,4)
    return f
def forest():
    v=read('analysis/intervals.csv')
    f,axs=plt.subplots(1,3,figsize=(7.05,1.79))
    f.subplots_adjust(left=.139,right=.975,bottom=.162,top=.804,wspace=.199)
    for i,(ax,m,lab,limit,d) in enumerate(zip(axs,['T_pp','D10k','A10k'],['Timely per exit (pp)','Affected / 10,000','All misses / 10,000'],[4.35,33,34],[2,15,15])):
        ax.set_axisbelow(True);ax.grid(axis='y',visible=False)
        ax.axhspan(-.5,1.5,color='#f2f5fa',zorder=0)
        ax.axvline(0,c='#31363b',ls='--',lw=.96)
        for p,ph in enumerate(['issues','calendar']):
            for g,method in enumerate(['date','week']):
                a=next(q for q in v if (q['panel'],q['group'],q['metric'])==(ph,method,m))
                lo,mu,hi=[float(a[k])for k in ['low','estimate','high']]
                c=[blue,red][g]
                ax.errorbar(mu,3-2*p-g,xerr=[[mu-lo],[hi-mu]],marker='os'[g],color=c,mfc='white'if g else c,ms=4.8,mew=1.0,capsize=3,elinewidth=1.36)
        ax.set_title('('+chr(97+i)+')  '+lab,fontsize=8.6,pad=5)
        ax.set_xticks(np.arange(-2,3)*d);ax.set_xlim(-limit,limit);ax.set_ylim(-.5,3.5)
        ax.set_yticks([3,2,1,0],['Tasks, day','Tasks, week','Dates, day','Dates, week']if i==0 else ['']*4)
    return f
def grids():
    data=jsonl('device/observations.jsonl')
    rows=[]
    for n in [1024,4096,8192]:
        for g in [4,8,14]:
            q=[i for i in data if (i['n'],i['gap'])==(n,g)]
            assert len(q)==6 and len(set(x['seed']for x in q))==3
            rows.append(dict(n=n,gap=g,pairs=3,**{a+'_'+k:statistics.median(r[k] for r in q if r['arm']==a)for a in ('keep','retire')for k in ('elapsed_ms','setup_ms')}))
    return rows
def surface(ax,x,y,z,zlabel,vmin=0,vmax=950,az=-58,el=23):
    x=np.array(x);y=np.array(y);xx,yy=np.meshgrid(x,y);zz=np.array(z)
    ax.set_proj_type('ortho');ax.view_init(elev=el,azim=az)
    ax.set_box_aspect((1.36,1.14,.87))
    ax.plot_surface(xx,yy,zz,vmin=vmin,vmax=vmax,cmap='Purples',edgecolor='#443657',linewidth=.57,antialiased=True,shade=False,rstride=1,cstride=1,alpha=.85)
    ax.scatter(xx,yy,zz,c='#371568',s=10,depthshade=False,edgecolors='white',linewidth=.5)
    ax.set_xticks(x);ax.set_yticks(y);ax.set_zlim(vmin,vmax)
    for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
        axis.pane.set_facecolor((.96,.96,.98,1));axis.pane.set_edgecolor((.75,.75,.78,.9))
        axis._axinfo['grid'].update(linewidth=.4,color='#c6c6ce')
        axis.line.set_linewidth(.6)
    ax.tick_params(labelsize=7,pad=-3)
    ax.set_zlabel(zlabel,fontsize=7.6,labelpad=-1.1)
    return ax
def a40():
    q=grids()
    f=plt.figure(figsize=(3.39,1.99))
    a=f.add_axes([.032,.087,.79,.974],projection='3d')
    z=np.reshape([r['retire_elapsed_ms']for r in q],(3,3))
    surface(a,[4,8,14],[1,4,8],z,'Resume (ms)',0,1000,az=-62,el=23)
    a.set_zticks([0,250,500,750,1000])
    a.set_xlabel('Gap (tokens)',labelpad=-5.2,fontsize=7.5)
    a.set_ylabel('Input (×1024)',labelpad=-5.6,fontsize=7.5)
    return f
def paired():
    d=read('analysis/validation_jobs.csv');z={}
    for r in d:
        if r['arm']in ('keep','retire'):z.setdefault(r['seed'],{})[r['arm']]=r
    v=[]
    for seed,q in sorted(z.items()):
        k,r=q['keep'],q['retire']
        assert k['N']==r['N'] and k['timing']==r['timing'] and k['digest']==r['digest']
        a={u:k[u]for u in ['panel','seed','site','day','N','departures']}
        for m,t in [('keep',k),('retire',r)]:
            a[m+'_T_pct']=100*float(t['onsite'])/int(t['exposed_exits'])if int(t['exposed_exits'])else None
            for key in ('onsite','exposed_exits','within','loss','D','A','gpu','network','ttft_p99'):
                a[m+'_'+key]=t[key]
        a['delta_T_pp']=a['retire_T_pct']-a['keep_T_pct'] if all(a[m+'_T_pct'] is not None for m in ['keep','retire'])else None
        for u in ['D','A','within','gpu','network','ttft_p99']:
            a['delta_'+u]=float(r[u])-float(k[u])
        v.append(a)
    assert len(v)==350 and {x['seed']for x in v if x['delta_T_pp'] is None}=={'791070037','791080111'}
    return v
def seedview():
    v=paired()
    f,axs=plt.subplots(2,3,figsize=(7.04,3.33),sharex='row',sharey='col')
    f.subplots_adjust(left=.098,right=.989,bottom=.144,top=.829,hspace=.238,wspace=.174)
    for p,(ph,lab) in enumerate([('issues','Tasks'),('calendar','Dates')]):
        sub=[x for x in v if x['panel']==ph]
        for j,(key,title,lim,ticks) in enumerate([('delta_T_pp','(a)  Timely per exit (pp)',57,[-50,-25,0,25,50]),('delta_D','(b)  Affected sessions',6,[-5,0,5]),('delta_A','(c)  All late sessions',8,[-6,-3,0,3,6])]):
            ax=axs[p,j];ax.axhline(0,color='#909aa3',lw=.53)
            for c,m,fn in [(blue,'o',lambda x:x>0),(red,'v',lambda x:x<0),('#939ca4','.',lambda x:x==0)]:
                pts=[(i,q[key])for i,q in enumerate(sub)if q[key]is not None and fn(q[key])]
                ax.scatter(*zip(*pts),s=11 if m!='.' else 9,marker=m,c=c,edgecolors='none',alpha=.88,zorder=3)
            ax.set_xlim(-4,len(sub)+3);ax.set_ylim(-lim,lim);ax.set_yticks(ticks)
            ax.set_xticks([0,50,100,150,215] if p==0 else [0,30,60,90,133])
            ax.tick_params(labelbottom=True,labelsize=7.3,pad=1.8)
            if j==0:ax.set_ylabel(lab,labelpad=1,fontweight='bold')
            if p==0:ax.set_title(title,fontsize=8.5,pad=3.1)
    h=[Line2D([0],[0],label=label,marker=m,color=c,lw=0,ms=s)for label,m,c,s in [('Positive','o',blue,4),('Zero','.', '#939ca4',5.5),('Negative','v',red,4.5)]]
    f.legend(handles=h,ncol=3,columnspacing=1.5,handletextpad=.15,loc='upper center',bbox_to_anchor=(.53,1.016))
    f.text(.543,.009,'Seed index within the panel',ha='center',fontsize=8.1)
    return f
def deviceview():
    v=grids()
    f,axs=plt.subplots(1,3,figsize=(7.05,2.42))
    f.subplots_adjust(left=.067,right=.978,top=.839,bottom=.245,wspace=.30)
    for i,(ax,k,t) in enumerate(zip(axs,['retire_setup_ms','retire_elapsed_ms','keep_elapsed_ms'],['(a) Retire setup','(b) Retire resume','(c) Keep resume'])):
        z=np.reshape([r[k]for r in v],(3,3))
        cm=mpl.colormaps['YlGnBu'];norm=Normalize(0,3300)
        ax.grid(False);img=ax.imshow(z,norm=norm,cmap=cm,aspect='auto')
        ax.set_xticks(range(3),['4','8','14']);ax.set_yticks(range(3),['1k','4k','8k'])
        ax.set_title(t,pad=4,fontsize=8.8);ax.set_xlabel('Gap (tokens)')
        for (y,x),n in np.ndenumerate(z):
            ax.text(x,y,str(round(n)),fontsize=8.2,ha='center',va='center',color='white'if n>1920 else '#162438')
    axs[0].set_ylabel('Input (tokens)')
    return f
if __name__=='__main__':
    for n,fn in [('sweep',sweep),('resource',frontier),('interval',forest),('a40gap',a40),('seedview',seedview),('deviceview',deviceview)]:
        save(fn(),n)

