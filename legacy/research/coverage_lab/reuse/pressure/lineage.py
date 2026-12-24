from proof import *
def label(q,o,v):
    if q[4]<o[5]:return 'unconfirmed'
    if not v:return 'changed_loss'
    if v[0]!=q[5]:return 'changed_state'
    assert abs(v[6]-q[9])<1e-7
    if q[8] and not v[3]:return 'gain'
    if not q[8] and v[3]:return 'harm'
    return 'still_timely' if q[8] else 'still_late'
def count():
    events=[];rows=[];todo=[]
    for ph in ['legacy','transfer']:
        c=Counter()
        for p,i in names('matched')['tasks']:
            if ph!=p:continue
            z=get(p,'spread',i)
            if not z['lost']:continue
            todo.append([p,i])
            recs=get(p,'spread_trials',i)
            for q,r in zip(z['lost'],recs,strict=True):
                o=z['orders'][q[0]]
                assert q==r['loss'] and o==r['order']
                for branch in ('source','recipient'):
                    assert r[branch]['digest']==z['row']['digest'] and r[branch]['timing']==z['row']['timing_digest']
                info=r['source']['info']
                t,n,nt,no=info['start']
                assert t==o[9]<=o[0]<=q[9] and n>0 and no<=q[0] and z['trace'][nt-1][-1]==1
                assert info['interventions']>=1 and r['recipient']['info']>=1
                g=label(q,o,r['source']['result']);b=label(q,o,r['recipient']['result'])
                check=[v for v in info['seen'] if v[3] and v[2]>0 and o[5]+512-v[1]==o[11] and v[0]<o[11]<=v[0]+v[2]]
                pair=int(g==b=='gain');no_order=int(pair and not info['matched_commit']);physical=int(no_order and check!=[])
                if pair:assert q[6] and q[7]
                c['source_'+g]+=1;c['recipient_'+b]+=1;c['pair']+=pair;c['no_order']+=no_order
                c['physical']+=physical;c['generation']+=int(q[5]=='gen' and no_order);c['cases']+=1
                events.append(dict(phase=ph,site=z['row']['site'],day=z['row']['day'],seed=i,host=q[1],sid=q[2],call=q[3],state=q[5],confirmed=q[4],exit_time=q[9],on_time=q[8],
                    receiver=o[1],donor=o[8],start=o[9],proposed=o[0],end=o[5],requested=o[11],free=o[10],charged=o[6],source=g,recipient=b,
                    both=pair,no_order=no_order,physical=physical,free_if_kept=check[0][0]if check else '',donor_if_kept=check[0][2]if check else ''))
        row=dict(phase=ph)
        for k in ['cases','pair','no_order','physical','generation']+[f+'_'+v for f in ['source','recipient']for v in ['gain','harm','still_timely','still_late','changed_loss','changed_state','unconfirmed']]:row[k]=c[k]
        print(row);rows.append(row)
    assert todo==names('upstream')['tasks']
    save('attribution',events);save('counts',rows)
if __name__=='__main__':count()
