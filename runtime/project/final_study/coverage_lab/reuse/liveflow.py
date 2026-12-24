"""Passive, local accounting of actual retired slots. Existing availability is used first.
No ledger balance authorizes an actual reservation. Real capacity remains controlled by the engine.
"""
from collections import defaultdict,Counter
from ds_retire_gate import consume

def flow(parent):
    class Ledger(parent):
        def attach_group(self):
            super().attach_group()
            self.rv=Counter()
            self.dsreuse_unused=defaultdict(list)
            self.tagged_reuse={}
            self.dsreuse_hits={}
            self.paid_log=[]
            self.dsreuse_when={}
            self.relinquish=None;self.adjusting=0
            self.policy_trace=[]
        def discard_credit(self,sid,reason):
            h=self.dsreuse_when.pop(sid,None)
            if h is None:return
            left=[]
            for record in self.dsreuse_unused[h]:
                if record[0]==sid:
                    self.rv[reason]+=record[1]
                else:left.append(record)
            self.dsreuse_unused[h]=left
        def clear_empty(self,h):
            for sid,n,when,src in self.dsreuse_unused[h.id][:]:
                if h.id not in self.live or h.leaving or not h.present:
                    self.discard_credit(sid,'depart')
                elif sid not in self.active or self.S[sid].host!=src or src not in self.live or self.H[src].leaving:
                    self.discard_credit(sid,'invalid')
        def reclaim(self,s):
            self.discard_credit(s.id,'renew')
            h=self.H[s.sb]
            self.use(h,'other',s)
            n=h.sb[s.id]
            assert not s.sb_busy and s.host!=s.sb and n>0
            self.rv['releases']+=1
            if self.admit_q:self.rv['under_queue']+=1
            self.rv['issued']+=n
            self.rv['unused_before']+=self.free(h,False)
            self.dsreuse_unused[h.id].append([s.id,n,self.now,s.host])
            self.dsreuse_when[s.id]=h.id
            self.tagged_reuse.pop(s.id,None)
            return super().drop_sb(s)
        def drop_sb(self,s):
            if s.sb is not None and self.relinquish==s.id:
                return self.reclaim(s)
            self.tagged_reuse.pop(s.id,None)
            return super().drop_sb(s)
        def issue_call(self,s):
            if s.calls[s.k][3] and s.rec is None and s.ready is None and s.xfer is None:
                self.discard_credit(s.id,'reset')
            return super().issue_call(s)
        def use(self,h,kind,s,old=0):
            if not self.dsreuse_unused.get(h.id):return
            self.clear_empty(h)
            q=self.dsreuse_unused[h.id]
            shortage=sum(a[1]for a in q)-self.free(h,False)
            if shortage<=0:return
            if kind=='backup':
                n=h.sb[s.id]-old
                left=sum(a[1]for a in q)
                free=self.free(h,False)+n
                assert shortage==consume(free,left,n)
                assert shortage<=h.sb[s.id]-old,(shortage,h.sb[s.id],old)
                assert all(a[0]!=s.id for a in q)
                self.rv['dependent']+=1
                self.rv['new'if not old else'extended']+=1
                self.tagged_reuse[s.id]=(h.id,len(self.paid_log))
                self.paid_log.append([self.now,h.id,s.host,s.id,s.k,h.sb[s.id]-512,shortage,sum(a[1]for a in q),q[0][0],q[0][2],free,n])
            self.rv[kind]+=shortage
            while shortage>0:
                take=min(shortage,q[0][1])
                q[0][1]-=take;shortage-=take
                if not q[0][1]:
                    donor=q.pop(0)
                    self.dsreuse_when.pop(donor[0],None)
        def check(self,h):
            y=super().check(h)
            if hasattr(self,'adjusting') and not self.adjusting:self.use(h,'other',None)
            return y
        def reserve(self,h,s,tok):
            self.use(h,'other',s)
            self.adjusting+=1
            try:y=super().reserve(h,s,tok)
            finally:self.adjusting-=1
            self.use(h,'foreground',s)
            return y
        def commit(self,s,h,p):
            self.use(h,'other',s)
            old=h.sb.get(s.id,0)
            if not old:
                self.discard_credit(s.id,'renew')
                self.tagged_reuse.pop(s.id,None)
            self.adjusting+=1
            try:y=super().commit(s,h,p)
            finally:self.adjusting-=1
            if y:self.use(h,'backup',s,old)
            return y
        def session_lost(self,s,h):
            if self.scoring() and s.id in self.tagged_reuse:
                hid,idx=self.tagged_reuse[s.id]
                if s.sb==hid:
                    self.dsreuse_hits[h.id,s.id]=[idx,s.k,s.sb_len,s.state]
            return super().session_lost(s,h)
        def summary(self,*args):
            z=super().summary(*args)
            events=[]
            for ex in z['exits_detail']:
                for r in ex['loss']:
                    k=(ex['host'],r['sid'])
                    if k not in self.dsreuse_hits:continue
                    idx,call,p,state=self.dsreuse_hits[k]
                    order=self.paid_log[idx]
                    events.append([idx,*k,call,p,state,int(r['usable']),int(r['promoted']),int(r['within']),r['fault_t'],r['hold']])
                    self.rv['lost']+=1
                    if p>=order[5]:
                        self.rv['confirmed_lost']+=1
                        self.rv['viable']+=int(r['usable'])
                        self.rv['promoted']+=int(r['promoted'])
                        self.rv['timely']+=int(r['within'] and r['promoted'])
            self.rv['unspent']=sum(item[1]for q in self.dsreuse_unused.values()for item in q)
            assert self.rv['issued']==sum(self.rv[k] for k in ('backup','foreground','reset','renew','invalid','depart','unspent','other'))
            assert self.rv['releases']>=z['changes'].get('released',0)
            assert len(events)==len(self.dsreuse_hits)
            z['reuse']=dict(stats=dict(self.rv),lost=events,orders=self.paid_log,trace=self.policy_trace)
            return z
    return Ledger




