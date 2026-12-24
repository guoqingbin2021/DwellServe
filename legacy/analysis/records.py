"""Generate an offline companion. Reanalyse published records without running inference."""
from figures import *
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from itertools import groupby
import gzip,hashlib,base64,shutil,sys
B=R/'build'/'records'
def combine():
    groups=[('Frozen','analysis/validation_jobs.csv'),('Stress','evidence/full_jobs.csv'),('Mask','analysis/cost_jobs.csv'),('Cost keep','evidence/duration_keep.csv'),('Development','evidence/dev.csv'),('Grid','evidence/resource_jobs.csv')]
    rows=[]
    for block,file in groups:
        for r in read(file):
            f=r.get('panel',r.get('phase'));arm=r.get('method',r.get('arm'))
            h=int(r['exposed_exits'])
            a={'seed':r['seed'],'family':block,'panel':f,'site':r['site'],'date':r['day'],'arm':arm,'setting':r.get('grid',r.get('percent','default')),'N':int(r['N']),'T_pct':100*float(r['onsite'])/h if h else None,'D':int(r['D']),'A':int(r['A']),'timely':r['within'],'lost':r.get('loss',''),'exposed_exits':h,'GPU_h':float(r['gpu']),'traffic_GB':float(r.get('charged_network_gb',r.get('network'))),'P99_s':r.get('ttft_p99',''),'wait_s':float(r['wait_sum'])/int(r['N']) if 'wait_sum'in r else None,'standby_pct':r.get('mean_mem',''),'peak_positions':r.get('peak',''),'source':file}
            rows.append(a)
    assert len(rows)==14530 and len({x['seed']for x in rows})==962
    return rows
def deviceinputs():
    two=read('evidence/two_host.csv')
    plan=json.loads((R/'protocol/hardware_inputs.json').read_bytes())
    for r in two:
        j=plan['two_host'][int(r['i'])]
        r.update(input_epoch=j['epoch'],order_index=j['order'].index(r['arm']),rep=j['rep'])
    a=read('evidence/a40_original.csv')
    for r in a:r['input_seed']=plan['slot_history']['base_seed']+plan['slot_history']['lengths'].index(int(r['n']))
    pair=jsonl('device/paired.jsonl')
    for r in pair:r['input_seed']=r['seed']+r['sid']
    return [jsonl('device/observations.jsonl'),pair,a,two]
def signs(q):
    rows=[]
    for ph in ['issues','calendar']:
        for k in ['delta_T_pp','delta_D','delta_A']:
            v=[r[k]for r in q if r['panel']==ph]
            rows.append(dict(panel=ph,metric=k,positive=sum(i>0 for i in v if i!=None),zero=v.count(0),negative=sum(i<0 for i in v if i!=None),undefined=v.count(None)))
    assert [tuple(r[k]for k in ['positive','zero','negative','undefined'])for r in rows]==[(48,142,25,1),(48,100,68,0),(76,65,75,0),(33,78,22,1),(36,53,45,0),(42,34,58,0)]
    return rows
def charts():
    f,axes=plt.subplots(1,3,figsize=(10.45,2.8))
    v=read('analysis/validation_summary.csv')
    for i,(metric,lab)in enumerate([('T','Timely per exit (%)'),('gpu','GPU hours'),('network','Traffic (TB)')]):
        ax=axes[i]
        ax.grid(axis='x',visible=False)
        for j,(a,c,h)in enumerate(zip(['keep','retire','repair','cost','limited'],['#80b4df','#ffbc73','#81caae','#ceb3df','#f0dc86'],['','///','\\\\','...','xx'])):
            ys=[float(next(r[metric]for r in v if r['arm']==a and r['site']=='all' and r['panel']==ph))/(1000 if i==2 else 1) for ph in ('issues','calendar')]
            ax.bar(np.arange(2)+(j-2)*.161,ys,.157,edgecolor='#454958',lw=.55,color=c,label=a.title(),hatch=h)
        ax.set_xticks([0,1],['Tasks','Dates']);ax.set_ylabel(lab,fontsize=10)
        ax.tick_params(labelsize=9);ax.set_ylim(0,ax.get_ylim()[1]*1.04)
    f.legend(*axes[0].get_legend_handles_labels(),ncol=5,loc='upper center',fontsize=9.4)
    f.subplots_adjust(left=.062,right=.99,top=.828,bottom=.14,wspace=.30)
    return f
def snap():
    v=read('evidence/snapshot_grid.csv')
    f=plt.figure(figsize=(10.45,3.94))
    for i,scenario in enumerate(['recorded','complete']):
        a=f.add_axes([.001+.50*i,.063,.435,.97],projection='3d')
        ns=[64,256,1024,4096];occ=[50,75,100]
        def val(n,h):
            r=next(x for x in v if x['scenario']==scenario and int(x['nodes'])==n and int(x['occupancy'])==h)
            return 100*int(r['fits_and_slot'])/int(r['calls'])
        z=[[val(n,h)for n in ns]for h in occ]
        surface(a,np.arange(4),occ,z,'Feasible calls (%)',0,5 if i==0 else 100,az=-59,el=27)
        a.set_xticklabels(['64','256','1,024','4,096'])
        a.set_xlabel('Logical nodes',fontsize=9,labelpad=4)
        a.set_ylabel('Occupancy (%)',fontsize=9,labelpad=3)
        a.set_zlabel('Feasible calls (%)',fontsize=9,labelpad=4)
        a.tick_params(labelsize=8,pad=0)
        a.set_title(['(a) Recorded prefixes','(b) Preloaded upper scenario'][i],fontsize=11,y=.922)
    return f
def build_data():
    B.mkdir(parents=True,exist_ok=True)
    d=combine();v=paired();s=signs(v);hardware=deviceinputs()
    out={'runs':d,'frozen_pairs':v,'signs':s,'a40_cells':grids(),'slot':hardware[0],'duo':hardware[1],'a40_history':hardware[2],'l20_transfer':hardware[3]}
    for k,rows in out.items():write(B/(k+'.csv'),rows)
    for f in ('sweep','resource','interval','seedview','deviceview','a40gap','arms','capacity'):
        fn=dict(sweep=sweep,resource=frontier,interval=forest,seedview=seedview,deviceview=deviceview,a40gap=a40,arms=charts,capacity=snap)[f]
        save(fn(),f,B/'figures')
    print('records',[(k,len(x))for k,x in out.items()],flush=True)
    return out

class Book:
    def __init__(self,data):
        self.pdf=PdfPages(B/'DwellServe-Seed-Atlas.pdf',metadata={'Title':'DwellServe | Seed and device records','Author':'','CreationDate':None})
        self.data=data
        self.count=0
    def title(self,sec,name,subtitle):
        self.count+=1
        f=self.f=plt.figure(figsize=(12,8.45),facecolor='white')
        def txt(x,y,s,size=9,color=ink,**kw):return f.text(x,y,s,fontsize=size,va='center',color=color,**kw)
        self.txt=txt
        txt(.045,.944,'DWELLSERVE     /     EXPERIMENTAL RECORDS',10,blue,fontweight='bold')
        txt(.955,.944,sec.upper(),10,purple,fontweight='bold',ha='right')
        txt(.045,.884,name,19,fontweight='bold')
        txt(.045,.838,subtitle,10,'#445565')
        f.add_artist(Line2D([.045,.955],[.073,.073],color='#bdcbd5',lw=.75))
        txt(.045,.039,'Data companion     /     Recorded observations and descriptive checks     /     Separate from the submission PDF',8.5,'#526674')
        txt(.955,.039,f'{self.count:02d}',10,blue,fontweight='bold',ha='right')
    def finish(self):
        self.pdf.savefig(self.f);plt.close(self.f)
    def image(self,name,box):
        a=self.f.add_axes(box);a.axis('off');a.imshow(plt.imread(B/'figures'/(name+'.png')))
    def overview(self):
        self.title('01    /    Interpretation','DwellServe   |   Seed and device records','How to trace a workload, reproduce a policy difference and distinguish a device timing from a simulated outcome.')
        for y,tag,title,details in [
            (.764,'01','Frozen workloads','350 paired site-days, five arms and 10,875 ordered exit rows. Tasks change the input bank on existing calendars.\nDates use additional calendars and the same new bank. The main seed tables retain both zero-departure days.'),
            (.62,'02','Development and resource controls','432 stress seeds recur across mask and policy controls. The 36 sweep seeds come from 180 development seeds.\nThe 14,530 rows in runs.csv include overlapping exports. Never treat them as 14,530 independent experiments.'),
            (.476,'03','Reading the tables','K denotes retention. R denotes active retirement. T is timely recovery per loss-bearing exit, in percent. D counts\nsessions with a late affected call. A counts sessions with any late call. D is a subset of A. A dash means undefined.'),
            (.332,'04','Hardware and control','Device panels report elapsed measurements. The one-slot test deliberately gives the recipient time to prepare.\nThe Docker grid measures logical feasibility on a CPU host. No conversion from logical nodes to physical GPUs is valid.'),
            (.188,'05','Machine-readable evidence','Open index.html locally to filter by seed, date, setting and arm. The CSVs keep input IDs, repeated trials, counts\nand resource charges. Reproduce the atlas with analysis/records.py in the accompanying code package.')]:
            self.txt(.048,y,tag,14,teal,fontweight='bold')
            self.txt(.102,y,title,12.5,ink,fontweight='bold')
            self.txt(.102,y-.058,details,10.25,'#364c5b',linespacing=1.55)
        self.finish()
        self.title('02    /    Frozen validation','Effects across all registered seeds','Retire minus Keep. A positive rate difference favors retirement. Fewer affected or late sessions favor retirement.')
        self.image('seedview',[.055,.242,.89,.544])
        self.txt(.065,.175,'Tasks     48 positive, 142 tied, 25 negative, 1 undefined.      Dates     33 positive, 78 tied, 22 negative, 1 undefined.',10.3,blue,fontweight='bold')
        self.txt(.065,.122,'For a seed ID, add the plotted index to 791070000 or 791080000. Compute pooled rates from exit totals, never from the mean of dots.',9.7)
        self.finish()
        self.title('03    /    Resource use','Five policies under the same nominal limits','Cost varies with the policy even at fixed memory, compute and bandwidth caps. All values below are replay outputs.')
        self.image('arms',[.035,.485,.93,.317])
        self.image('interval',[.045,.147,.91,.263])
        self.txt(.07,.102,'Paired 95% simultaneous intervals for Retire minus Keep. All six daily intervals cross zero. Weekly clusters are a sensitivity check.',9.6)
        self.finish()
        self.title('04    /    Development','Placement and resource sensitivity','The upper panels vary only standby memory on 36 fixed development days. The lower panels vary protection eligibility in H1 and H2.')
        self.image('sweep',[.035,.462,.93,.336]);self.image('resource',[.035,.111,.93,.318])
        self.finish()
        self.title('05    /    Static feasibility','Capacity under a single-domain loss','One host, 16 logical fault domains. All 24 configurations are shared between the 16- and 64-worker mappings. Vertical scales differ.')
        self.image('capacity',[.04,.298,.92,.498])
        self.txt(.07,.252,'Only the mesh vertices are observations. The vertical axis is the fraction of all primary calls with a standby, a slot and sufficient modeled time.',9.5)
        self.txt(.07,.196,'The preloaded control assumes a complete prefix without charging to build it. It is a hypothetical comparison. Neither view times a GPU restart.',9.5)
        self.txt(.07,.139,'At 4,096 nodes and 75% occupancy, the recorded case gives 228 / 6,144. A single loss of domain 0 contributes 11 / 381 to those totals.',9.5,blue,fontweight='bold')
        self.finish()
        self.title('06    /    Measured GPU timings','Single-slot recovery on one A40','Top left shows the observed median latency after preparation. Heatmap cells below report milliseconds. Each cell has three paired seeds.')
        self.image('a40gap',[.03,.454,.51,.35])
        for i,txt in enumerate(['27 pairs, 54 synchronized paths','36 layers and five greedy tokens match','27 / 27 prepared paths within one second','0 / 27 cold paths within one second','18 / 27 after adding 294.52 ms to Retire','Setup precedes the local socket disconnect.']):
            self.txt(.531,.744-i*.049,txt,10.4,blue if i==0 else ink,fontweight='bold'if i==0 else 'normal')
        self.image('deviceview',[.035,.098,.93,.322]);self.finish()
    def table(self,tag,name,subtitle,head,body,widths,foot,limit=32,tint=()):
        assert len(head)==len(widths)and all(len(r)==len(head)for r in body)
        cuts=np.r_[.045,.045+.91*np.cumsum(widths)/sum(widths)]
        for j in range(0,len(body),limit):
            sub=body[j:j+limit]
            self.title(tag,name,f'{subtitle}     /     Rows {j+1}–{j+len(sub)} of {len(body)}')
            def band(y,h,col):self.f.add_artist(Rectangle((.045,y-h/2),.91,h,transform=self.f.transFigure,fc=col,ec='none',zorder=-1))
            band(.777,.037,'#e2eef5')
            for ix,t in enumerate(head):self.txt((cuts[ix]+cuts[ix+1])/2,.777,t,8.7,ink,fontweight='bold',ha='center')
            height=min(.034,.603/limit)
            for i,row in enumerate(sub):
                y=.754-height*(i+.5)
                if i%2:band(y,height,'#f1f5f8')
                for k,c in enumerate(row):
                    clr=ink
                    if k in tint and c!='–':clr=blue if float(c)>0 else red if float(c)<0 else '#788490'
                    self.txt((cuts[k]+cuts[k+1])/2,y,c,8.9,clr,ha='center')
            self.txt(.045,.109,foot,9,'#344b59');self.finish()
    def pairedtables(self):
        v=self.data['runs']
        def pp(n):return f'{n:.2f}' if n is not None else '–'
        for group,panel,arms,hdr in [
            ('Frozen','issues',('keep','retire'),'Frozen validation   /   Tasks'),
            ('Frozen','calendar',('keep','retire'),'Frozen validation   /   Dates'),
            ('Stress','legacy',('keep','spread'),'Stress workload   /   H1'),
            ('Stress','transfer',('keep','spread'),'Stress workload   /   H2'),
            ('Development','original',('duration.keep','duration.release'),'Cost placement   /   Development'),
            ('Development','later',('duration.keep','duration.release'),'Cost placement   /   Later check')]:
            records=[q for q in v if q['family']==group and q['panel']==panel and q['arm']in arms and q['setting']in ('default','m20')]
            z={}
            for r in records:z.setdefault(r['seed'],{})[r['arm']]=r
            out=[]
            for s,q in sorted(z.items()):
                a,b=[q[m]for m in arms];assert a['N']==b['N']
                u,vv=a['T_pct'],b['T_pct']
                out.append([s,a['site'].upper(),a['date'],a['N'],pp(u),pp(vv),pp(vv-u if u is not None and vv is not None else None),a['D'],b['D'],a['A'],b['A'],b['D']-a['D'],b['A']-a['A'],f"{b['GPU_h']-a['GPU_h']:.2f}",f"{b['traffic_GB']-a['traffic_GB']:.1f}"])
            self.table('Paired seed ledger',hdr,'K = Keep     R = Retire     Differences are R minus K. T is a percentage.',['Seed','Site','Date','N','K T','R T','ΔT pp','K D','R D','K A','R A','ΔD','ΔA','ΔGPU h','ΔGB'],out,[10,8,11,5,6,6,7,5,5,5,5,5,5,7,7],'Blue indicates positive change, orange negative. See runs.csv for the other policies. One seed may contain several loss-bearing departures.',32,(6,11,12))
    def devices(self):
        d=self.data;v=d['slot'];out=[]
        for s in sorted({q['seed']for q in v}):
            a,b=[next(x for x in v if x['seed']==s and x['arm']==arm)for arm in ['keep','retire']]
            out.append([s,b['n'],b['gap'],b['prepared'],*[f'{x:.2f}'for x in [b['setup_ms'],a['elapsed_ms'],b['elapsed_ms'],b['elapsed_ms']+294.52]],'yes' if b['elapsed_ms']+294.52<=1000 else 'no'])
        self.table('Device records','One-slot A40 pairs','K = Keep     R = Retire     Times are milliseconds.',['Seed','Input','Gap','Prepared','R setup','K resume','R resume','R + delay','≤ 1 s with delay'],out,[10,8,6,9,9,9,9,10,12],'Delay is a 294.52 ms arithmetic surcharge. The slot.csv file retains order, preparation, EOF, next-token and continuation checks.',27)
        both=d['duo'];out=[]
        for k in sorted({(q['n'],q['rep'],q['ix'])for q in both}):
            z=[q for q in both if (q['n'],q['rep'],q['ix'])==k]
            assert len(z)==4
            u=[max(q['elapsed'] for q in z if q['split']==m)*1000 for m in (0,1)]
            out.append([z[0]['seed'],k[0],k[1],next(q['gap']for q in z if q['sid']==0),next(q['gap']for q in z if q['sid']==1),*[f'{v:.2f}'for v in u],*['yes' if v<=1000 else 'no' for v in u]])
        self.table('Device records','Concurrent A40 pairs','Each row times the slower session. The base seed is shared across gap pairs.',['Base seed','Input','Repeat','Gap 0','Gap 1','Serial ms','Parallel ms','Serial ≤ 1 s','Parallel ≤ 1 s'],out,[10,8,8,6,6,10,10,11,12],'Two A40 processes. See duo.csv for all 144 individual recoveries and the session-specific input seeds.',36)
        out=[];old=d['a40_history']
        for k in sorted({(int(q['n']),int(q['missing'])) for q in old}):
            t=sorted([q for q in old if (int(q['n']),int(q['missing']))==k],key=lambda r:int(r['run']))
            out.append([t[0]['input_seed'],*k,*[f"{float(r['seconds'])*1e3:.2f}"for r in t],sum(float(r['plus_notice'])<=1 for r in t)])
        self.table('Device records','A40 boundary study','Each input is repeated five times. Card and input length vary together.',['Input seed','Input','Gap','Run 1','Run 2','Run 3','Run 4','Run 5','≤ 1 s with delay'],out,[10,7,6,8,8,8,8,8,15],'All times are milliseconds before illustrative notification delay. The last column adds 294.5153 ms and counts timely runs.',15)
        out=[];t=d['l20_transfer']
        for i in range(24):
            r=[q for q in t if int(q['i'])==i];assert len(r)==6
            out.append([i,r[0]['input_epoch'],r[0]['q'],r[0]['m'],*[f"{float(next(x['ms']for x in r if x['arm']==a)):.2f}"for a in ['cold','previous','full','guard','replay8','retain4']]])
        self.table('Device records','L20 transfer interruption','Times to next token in ms. Input epoch identifies synthetic inputs.',['Case','Epoch','q','m','Cold','Previous','Full','Guard','Replay 8','Retain 4'],out,[7,9,7,7,10,10,9,9,9,10],'The last two paths agree with all 36 layers and 16 continuation tokens. See l20_transfer.csv for the other paths and extra preparation.',24)
    def close(self):self.pdf.close();print(self.count,'pages',flush=True)
def generate():
    data=build_data()
    book=Book(data);book.overview();book.pairedtables();book.devices();book.close()
    from explore_records import html
    html(B,data,read)
if __name__=='__main__':generate()

