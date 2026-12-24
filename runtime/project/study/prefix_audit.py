"""Passive lifecycle log and event-by-event diagnostic replay. No instrumentation used for scheduling."""
from policy_run import *
import policy_run
from unittest.mock import patch
from profile_cost import mixed
from inspect import currentframe

class Events(Observe):
    def session_lost(self,s,h):
        if not self.scoring():return super().session_lost(s,h)
        snapshot=self.at_exit[self.now,s.id]
        end=self.removed.get(s.id,(-1,'none'))
        outcome=super().session_lost(s,h)
        record=self.exits[h.id]['loss'][-1]
        record.update(snapshot)
        record['last_change'],record['last_cause']=end
        if record['promoted']:self.removed[s.id]=(self.now,'prior_promotion')
        if record['usable']:cause="promoted"
        elif snapshot["pre_dest"] is not None:
            if snapshot['tied']:cause="joint_exit"
            elif not snapshot['room']:cause="blocked_slot"
            elif not snapshot['pre_prefix']:cause="building"
            elif end[0]==self.now:cause="batch_"+end[1]
            else:cause="batch_unavailable"
        else:cause=end[1] if end[1]!="none" else "never_created"
        record['cause']=cause
        return outcome

class History(Recovery):
    def attach_group(self):
        self.at_exit={};self.removed={};self.reviews={};self.dispatch_stamp={};self.oracle_done=False
        super().attach_group()
        mark=self.on_freeze
        def freeze(ids,arg):
            for i in ids:self.inspect_host(i,set(ids))
            mark(ids,arg)
        self.on_freeze=freeze
    def on_hntc(self,hid,arg):
        self.inspect_host(hid,{hid})
        return super().on_hntc(hid,arg)
    def inspect_host(self,hid,exiting):
        if not self.scoring():return
        for sid in self.H[hid].prim:
            s=self.S[sid]
            if s.host!=hid or (self.now,sid) in self.at_exit:continue
            target=self.H[s.sb] if s.sb is not None else None
            room=target is not None and self.free(target,True)>=self.bud(s,s.ctx+512)
            late=False
            if s.state in ('gen','intr'):
                c=self.calls[self.index[s.id,s.k]]
                late=c[2]+c[4]+(self.now-s.stall_t if s.state=='intr' else 0.)>self.W['slo']
            elif s.state=='queued' or s.pend:late=self.now-s.call_t>self.W['slo']
            recent,why=self.reviews.get(sid,(None,'not_seen'))
            last,requested=self.dispatch_stamp.get(sid,(None,0))
            info=dict(pre_dest=s.sb,pre_prefix=s.sb_len,pre_busy=s.sb_busy,room=room,tied=s.sb in exiting,
                      aged=self.now-last if last is not None else None,requested=requested,review=why,
                      last_review=self.now-recent if recent is not None else None,pre_late=late,
                      add=max(0,min(1024,s.ctx-s.sb_len)) if s.sb_len else 0,
                      device_space=self.free(target,False)if target else 0,
                      global_space=int(self.P['limit']*self.g.cap*len(self.live))-self.mass,
                      local_queue=self.queue(target)if target else None,concurrent=target.ngen if target else None)
            self.at_exit[self.now,sid]=info
            if self.oracle is not None and self.oracle[:2]==(self.now,sid):
                assert not self.oracle_done and s.sb==self.oracle[2] and not s.sb_busy and room and s.sb not in exiting
                k=self.oracle[3]
                assert 0<k<=s.ctx-s.sb_len and min(info['device_space'],info['global_space'])>=k
                # Diagnostic intervention only: give a fully constructed longer prefix at this instant.
                # No compute is billed. All physical reservations, quota shrink and later events still run.
                target.sb[sid]+=k
                self.mass+=k
                s.sb_len+=k
                self.check(target)
                self.oracle_done=True
    def drop_sb(self,s):
        if s.sb is not None:
            name=currentframe().f_back.f_code.co_name
            causes={'evict_sb':'primary_eviction','on_hntc':'backup_departed','on_hdep':'backup_departed' if self.H[s.sb].leaving else 'pool_shrink',
                    'issue_call':'compaction','session_lost':'previous_refusal','flush':'batch_cold','on_gend':'done','shrink':'pool_shrink'}
            self.removed[s.id]=self.now,causes.get(name,name)
        return super().drop_sb(s)
    def candidates(self,s,work,mem,credit):
        bids=super().candidates(s,work,mem,credit)
        if self.scoring():
            if any(b.value>0 for b in bids):why='positive_not_selected'
            elif not self.available(s):why='ineligible'
            elif s.sb is None and not credit:why='no_credit'
            elif self.forecasts.get(s.host)==0.:why='zero_risk'
            elif bids:why='zero_gain'
            else:why='screen_or_no_capacity'
            self.reviews[s.id]=self.now,why
        return bids
    def commit(self,s,h,p):
        ok=super().commit(s,h,p)
        if ok:
            self.dispatch_stamp[s.id]=self.now,p
            self.reviews[s.id]=self.now,'issued'
        return ok
def replay(job,pack,arm,unit,intervene=None):
    class Inspect(History):oracle=intervene
    with patch.object(policy_run,'Recovery',Inspect),patch.object(policy_run,'Observe',Events):
        return policy_run.evaluate(job,pack,arm,unit)
def row_events(r):
    for ex in r["exits_detail"]:
        for z in ex["loss"]:
            yield dict(seed=r['seed'],site=r['site'],domain=r['domain'],size=r.get('group_size',0),arm=r['arm'],src=ex['host'],**z)
def worker(arg):
    job,unit,path=arg
    pack=prepare(job)
    with gzip.open(HERE/'runs/policy_test'/path.name,'rb') as f:refs={r['arm']:r for r in json.load(f)}
    events=[];twins=[]
    for a in ['coupled','matched_bound']:
        r=replay(job,pack,a,unit)
        for k in ['digest','D','A','G','H','loss','ready1','within','place_hash','plan_hash','dispatch_hash']:
            assert r[k]==refs[a][k],(job,a,k)
        for e in row_events(r):
            events.append(e)
            if job['domain']!='trace' or e["within"] or not e['usable']:continue
            for what,bump in [('block',e['add']),('full',e['old_ctx']-e['prefix'])]:
                check=dict(arm=a,seed=job['seed'],sid=e['sid'],k=e['k'],t=e['t'],kind=what,tokens=bump,slack_old=e["old_ctx"]-e["prefix"])
                twins.append(check)
                if bump<=0:check.update(status='at_limit');continue
                if e["pre_busy"] or e['pre_dest']!=e['target'] or e["pre_prefix"]!=e["prefix"] or e["tied"] or not e["room"]:
                    check.update(status='unavailable');continue
                if min(e["device_space"],e["global_space"])<bump:
                    check.update(status='no_memory');continue
                if what=='full' and bump==e['add']:
                    check.update(twins[-2],kind='full',shared=True)
                    continue
                alt=replay(job,pack,a,unit,(e['t'],e['sid'],e['target'],bump))
                x,=[c for c in row_events(alt)if (c['t'],c['sid'],c['k'])==(e['t'],e['sid'],e['k'])]
                check.update(status="replayed",shared=False,saved=int(x["within"]),deltaD=alt["D"]-r["D"],deltaA=alt["A"]-r["A"],
                      before=e["ready"],after=x["ready"],promoted=x["promoted"],extra_used=x["prefix"]==e["prefix"]+bump)
    tmp=path.with_suffix('.tmp')
    with gzip.open(tmp,'wt',encoding='utf8')as f:f.write(dump([events,twins]))
    tmp.replace(path)
    return job['seed']
def main():
    folder=HERE/'runs/prefix_audit'
    folder.mkdir(exist_ok=True)
    plan=folder/'plan.json'
    files=sources()
    for p in [HERE/'prefix_audit.py',HERE/'runs/policy_test/plan.json']+list((HERE/'runs/policy_test').glob('*.gz')):
        files[p.relative_to(ROOT).as_posix()]=digest(p)
    if not plan.exists():
        cfg=dict(jobs=schedule('test'),sources=files,unit=economics()['cost_rate'],
          purpose='Instrument all historical matched_bound and coupled replays. Only failed warm exposures on sites receive separate post-hoc free-prefix tests, with original memory checks. No adaptive policy reads this log.')
        plan.write_text(dump(cfg),encoding='utf8')
    cfg=json.loads(plan.read_bytes())
    assert cfg['sources']==files
    dest=lambda j:folder/(str(j['seed'])+'.json.gz')
    todo=[(j,cfg['unit'],dest(j))for j in cfg['jobs']if not dest(j).exists()]
    random.Random(706).shuffle(todo)
    print(digest(plan),len(todo),flush=True)
    with ProcessPoolExecutor(max_workers=16) as pool:
        futures=[pool.submit(worker,item)for item in todo]
        for i,f in enumerate(as_completed(futures)):print(f.result(),i+1,len(todo),flush=True)
    exposures=[];twins=[]
    for job in cfg['jobs']:
        with gzip.open(dest(job),'rb')as f:e,b=json.load(f)
        exposures.extend(e);twins.extend(b)
    save("prefix-exposures.csv",exposures)
    save("prefix-counterfactual.csv",twins)
    print('done',len(exposures),len(twins))
if __name__=='__main__':main()

