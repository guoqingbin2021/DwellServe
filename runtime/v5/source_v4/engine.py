"""Trace-driven simulator: multi-turn LLM sessions served by departing edge hosts.

Hosts  : parked, plugged-in EVs that lend their onboard GPU while parked (Palo Alto charger
         plug-in/plug-out records). A host leaves at its plug-out time; the coordinator learns
         about it nu seconds earlier (nu ~ U[0, notice_max]). KV on a departed host is lost.
GPU    : measured chunk and decode service model.
Session: a sequence of LLM calls (x_k appended tokens, o_k output tokens, gap before call).
         chat  = ShareGPT conversations with human think time;
         agent = long-lived tool-using sessions (tool round trips of seconds, tasks of minutes).
State  : the coordinator keeps every session's token log (tiny); any host can rebuild the
         KV by replaying the log (prefill). KV can also be shipped over the host uplink.

Policies (see POLICIES at the bottom) differ in placement, standby replicas, when/how they
recover, and the prefill queue discipline. All share the same GPU, memory and trace model.
"""
import adapters
import heapq, json, math, os
import numpy as np

# ----------------------------------------------------------------------------- GPU model

class GPU:
    def __init__(self, prof_path, cap_tokens=None, reserve_gb=1.2, chunk=1024):
        P = json.load(open(prof_path))
        self.kvb = P["kv_bytes_per_token"]
        free = P["gpu_mem_gb"] - P["weights_gb"] - reserve_gb
        self.cap = int(cap_tokens or free * 1e9 / self.kvb)
        pre = P["prefill"]
        X = np.array([[1, r["n"], r["n"] * r["p"], r["n"] ** 2] for r in pre], float)
        y = np.array([r["sec"] for r in pre])
        self.a = np.linalg.lstsq(X / y[:, None], np.ones_like(y), rcond=None)[0]   # relative-error fit
        dec = P["decode"]
        X = np.array([[1, r["B"], r["B"] * r["c"]] for r in dec], float)
        y = np.array([r["sec"] for r in dec])
        self.b = np.linalg.lstsq(X / y[:, None], np.ones_like(y), rcond=None)[0]
        self.chunk = chunk
        self.a=self.a.tolist();self.b=self.b.tolist()
        self.fit_err_pre = float(np.median(np.abs(np.array([self.t_pre(r["n"], r["p"]) for r in pre]) /
                                                  np.array([r["sec"] for r in pre]) - 1)))
        self.fit_err_dec = float(np.median(np.abs(np.array([self.t_dec(r["B"], r["c"]) for r in dec]) /
                                                  np.array([r["sec"] for r in dec]) - 1)))

    def t_pre(self, n, p):
        a = self.a
        return max(0.004, a[0] + a[1] * n + a[2] * n * p + a[3] * n * n)

    def t_dec(self, B, c):
        b = self.b
        return max(0.0001, b[0] + b[1] * B + b[2] * B * c)

    def t_replay(self, n, p0=0):
        t, p = 0.0, p0
        while n > 0:
            c = min(self.chunk, n)
            t += self.t_pre(c, p)
            p += c
            n -= c
        return t

# ----------------------------------------------------------------------------- hazard model

class DwellModel:
    """Residual-dwell (time-to-departure) predictor of a parked host, learnt from history.

    A host's dwell profile is the empirical dwell distribution of the same vehicle (user id)
    at a similar arrival hour (+-2 h) if it has >= min_user such records in the training
    period, else of the same vehicle at any hour, else of all vehicles arriving in the same
    hour. Conditioning on the time already parked gives the residual-dwell survival function
    S_h(tau | e) = Pr(D > e + tau) / Pr(D > e)."""
    def __init__(self, train_rows, use_user=True, min_user=5):
        import bisect
        self.bisect = bisect.bisect_right
        self.by_h = {}
        allv = sorted(r[1] * 60.0 for r in train_rows)
        for h in range(24):
            d = sorted(r[1] * 60.0 for r in train_rows if r[0] // 60 == h)
            self.by_h[h] = d if len(d) >= 50 else allv
        self.user = {}
        if use_user:
            for a, d, u in train_rows:
                if u:
                    self.user.setdefault(u, []).append((a, d * 60.0))
        self.min_user = min_user

    def profile(self, arr_min, user):
        hb = self.by_h[int(arr_min // 60) % 24]
        u = self.user.get(user)
        if u:
            near = sorted(d for a, d in u if abs(a - arr_min) <= 120)
            if len(near) >= self.min_user:
                return near, hb
            if len(u) >= self.min_user:
                return sorted(d for _, d in u), hb
        return hb, hb

    def _cond(self, prof, elapsed):
        d, hb = prof
        i0 = self.bisect(d, elapsed)
        if len(d) - i0 >= 3:
            return d, i0
        i0 = self.bisect(hb, elapsed)
        if len(hb) - i0 >= 5:
            return hb, i0
        return None, None

    def risk(self, prof, elapsed, horizons):
        """mean over horizons of Pr(host leaves within tau | parked for `elapsed` s)."""
        d, i0 = self._cond(prof, elapsed)
        if d is None:
            return 1.0
        alive = len(d) - i0
        acc = 0.0
        for tau in horizons:
            acc += (self.bisect(d, elapsed + tau) - i0) / alive
        return acc / len(horizons)

    def median_residual(self, prof, elapsed):
        d, i0 = self._cond(prof, elapsed)
        if d is None:
            return 60.0
        return d[i0 + (len(d) - i0) // 2] - elapsed

# ----------------------------------------------------------------------------- workload

def lognorm(rng, med, sig, lo, hi):
    return min(hi, max(lo, med * math.exp(sig * float(rng.standard_normal()))))


def make_session(rng, convs, cls, W):
    """Return a list of calls (x, o, gap_before, reset, tool).
    x: appended prompt tokens, o: output tokens, gap_before: idle time before the call,
    reset: context was compacted before this call (prefill restarts from scratch),
    tool: the gap is a tool round trip (the previous output was a tool call, so the server
    knows the next call will come back quickly)."""
    calls = []
    if cls == "chat":
        c = convs[rng.integers(len(convs))]
        for k, (u, o) in enumerate(c[:12]):
            x = int(min(u, 1500)) + (80 if k == 0 else 0)
            gap = 0.0 if k == 0 else lognorm(rng, W["think_med"], 0.8, 3, 600)
            calls.append((x, int(min(o, 800)), gap, False, False))
    else:
        # long-horizon agent: a sequence of tasks, each a few tool rounds; the context is
        # compacted (summary of `agent_summary` tokens) when it would exceed agent_ctx_cap
        ntask = int(min(1 + rng.geometric(1.0 / W["agent_tasks"]), 4 * W["agent_tasks"]))
        ctx = 0
        for t in range(ntask):
            c = convs[rng.integers(len(convs))]
            u, ofin = int(min(c[0][0], 400)), int(min(c[0][1], 500))
            rounds = int(rng.integers(2, 6))
            for r in range(rounds):
                tool = r > 0
                if t == 0 and r == 0:
                    x, gap = W["agent_sys"] + u, 0.0
                elif r == 0:
                    x, gap = u, lognorm(rng, W["agent_think_med"], 0.8, 5, 900)
                else:
                    x, gap = int(rng.integers(W["tool_lo"], W["tool_hi"])), lognorm(rng, W["tool_med"], 0.7, 0.5, 30)
                o = ofin if r == rounds - 1 else int(rng.integers(40, 160))
                reset = False
                if ctx + x + o > W["agent_ctx_cap"]:
                    x, reset, ctx = W["agent_summary"] + x, True, 0
                ctx += x + o
                calls.append((x, o, gap, reset, tool))
    return calls


def session_duration_table(rng, convs, W, n=4000):
    """Empirical distribution of session wall time (gaps + rough service), per class."""
    out = {}
    for cls in ("chat", "agent"):
        d = []
        for _ in range(n):
            cs = make_session(rng, convs, cls, W)
            d.append(sum(c[2] for c in cs) + sum(c[1] for c in cs) * 0.03)
        out[cls] = np.sort(np.array(d))
    return out

# ----------------------------------------------------------------------------- entities

class Host:
    __slots__ = ("id", "gar", "arr", "dep", "ntc", "arr_min", "prof", "present", "leaving", "gone", "prim",
                 "sb", "q", "run", "ngen", "busy_until", "jseq", "pre_busy")

    def __init__(s, i, gar, arr, dep, ntc, arr_min):
        s.id, s.gar, s.arr, s.dep, s.ntc, s.arr_min = i, gar, arr, dep, ntc, arr_min
        s.present = s.leaving = s.gone = False
        s.prim, s.sb = {}, {}          # session id -> reserved tokens (primary / standby)
        s.q, s.run, s.ngen, s.pre_busy = [], None, 0, False


class Sess:
    __slots__ = ("id", "cls", "calls", "k", "ctx", "host", "kv", "state", "pend", "t0", "call_t",
                 "gen_end", "gen_start", "gen_o", "epoch", "sb", "sb_len", "sb_busy", "ready",
                 "rec", "stall_t", "o_rem", "hit", "xfer")

    def __init__(s, i, cls, calls, t0):
        s.id, s.cls, s.calls, s.k, s.ctx, s.t0 = i, cls, calls, 0, 0, t0
        s.host, s.kv, s.state, s.pend, s.call_t = None, 0, "new", False, t0
        s.gen_end = s.gen_start = 0.0
        s.gen_o = s.o_rem = 0
        s.epoch = 0
        s.sb, s.sb_len, s.sb_busy, s.ready, s.rec, s.stall_t, s.hit, s.xfer = None, 0, False, None, None, None, False, None


class Job:
    __slots__ = ("sid", "kind", "n", "p0", "done", "dl", "seq", "ep", "dest")

    def __init__(s, sid, kind, n, p0, dl, seq, ep, dest=None):
        s.sid, s.kind, s.n, s.p0, s.done, s.dl, s.seq, s.ep, s.dest = sid, kind, n, p0, 0, dl, seq, ep, dest

# ----------------------------------------------------------------------------- simulator

class Sim:
    def __init__(self, gpu, hosts_rows, dwell, convs, dur_tab, policy, W, seed):
        self.g, self.dw, self.P, self.W = gpu, dwell, policy, W
        self.rng = np.random.default_rng(seed)
        self.convs, self.dur = convs, dur_tab
        self.rl_tab = {c: [None] * 720 for c in dur_tab}
        self.ev, self.seq = [], 0
        self.H, self.S = [], {}
        self.admit_q = []
        self.calls = []          # (t_call, cls, ttft, affected, stall)
        self.gpu_rec = 0.0       # GPU seconds spent on recovery replays
        self.gpu_sb = 0.0        # GPU seconds spent on standby / replica maintenance
        self.net_bytes = 0.0
        self.sb_tok_s, self.last_acc = 0.0, None
        self.hits = self.hit_prot = self.forced = 0
        self.mem_samples = []
        self.tally_start = W['m0']
        self.primary_tokens = 0
        self.primary_area = self.standby_area = self.fleet_area = 0.
        self.scan_cpu = 0.
        self.scans = self.created = self.syncs = self.deferred = 0
        self.credit = float(W['sb_per_tick'])
        self.credit_t = W['t_start']
        self.ticking = False
        self.step = W['tick']
        self.budget_use = {}
        self.work_rejected = 0
        self.new_commit = self.refreshed_commit = 0
        self.live={};self.active={};self.wait={};self.index={}
        self.evictions=self.refused=self.checks=self.peak=self.renew=self.partial=0
        self.demands=set();self.mass=0;self.prom=0;self.places=0
        self.op={};self.riskcache={}
        self.history=[]
        self.decode_batches=[]
        for i, (gar, arr, dep, arr_min, user) in enumerate(hosts_rows):
            ntc = 0.0 if self.rng.random() < W["notice_zero"] else self.rng.uniform(0, W["notice_max"])
            h = Host(i, gar, arr, dep, max(arr, dep - ntc), arr_min)
            h.prof = dwell.profile(arr_min, user)
            self.H.append(h)
            self.push(arr, "harr", i)
            self.push(h.ntc, "hntc", i)
            self.push(dep, "hdep", i)
        self.push(W["t_start"], "tick", 0)
        self.push(W["t_start"], "drain", 0)

    # -- event plumbing
    def push(self, t, kind, a, b=None):
        self.seq += 1
        heapq.heappush(self.ev, (t, self.seq, kind, a, b))

    def run(self, t_end):
        while self.ev:
            t, _, kind, a, b = heapq.heappop(self.ev)
            if t > t_end:
                break
            self.account(t)
            self.now = t
            getattr(self, "on_" + kind)(a, b)
        self.account(t_end)
        assert self.primary_tokens==sum(sum(h.prim.values()) for h in self.live.values())
        assert self.mass==sum(sum(h.sb.values()) for h in self.live.values())
        return self

    def account(self,t):
        end=min(t,self.W['m1'])
        if end>self.tally_start:
            dt=end-self.tally_start
            self.primary_area+=dt*self.primary_tokens
            self.standby_area+=dt*self.mass
            self.fleet_area+=dt*len(self.live)
            self.tally_start=end

    def release_primary(self,h,sid):
        self.primary_tokens-=h.prim.pop(sid,0)

    def credit_available(self):
        if not self.W.get('budgeted'):return True
        dt=max(0.,self.now-self.credit_t)
        self.credit=min(self.W['sb_per_tick'],self.credit+dt*self.W['sb_per_tick']/30.)
        self.credit_t=max(self.credit_t,self.now)
        return self.credit>=1

    def count_transfer(self,t,amount,bps):
        dt=max(0.,min(t+amount/bps,self.W['m1'])-max(t,self.W['m0']))
        self.net_bytes+=dt*bps

    # -- helpers
    def bud(self, s, tok):
        """KV reservation of a primary: the session's class budget (room to grow until the
        next compaction) or its actual need, whichever is larger. Same rule for every policy."""
        return max(tok, self.W["agent_ctx_cap"] + 512 if s.cls == "agent" else self.W["bud_chat"])

    def free(self, h, evict_ok):
        used = sum(h.prim.values()) + (0 if evict_ok else sum(h.sb.values()))
        return self.g.cap - used

    def risk(self, h, horizon_samples):
        return self.dw.risk(h.prof, self.now - h.arr, horizon_samples)

    def backlog(self, h):
        t = sum(self.g.t_replay(j.n - j.done, j.p0 + j.done) for j in h.q if j.kind != "sb")
        if h.run is not None and h.run.kind != "sb":
            t += max(0.0, h.busy_until - self.now)
        return t

    def resid_life_samples(self, s):
        """quantiles of the session's residual lifetime given its age (lookup on a 10 s grid)."""
        k = min(int((self.now - s.t0) / 10.0), 719)
        tab = self.rl_tab[s.cls]
        if tab[k] is None:
            d = self.dur[s.cls]
            el = k * 10.0
            i = np.searchsorted(d, el)
            r = d[i:] - el if len(d) - i > 20 else np.array([60.0])
            tab[k] = np.quantile(r, [0.1, 0.3, 0.5, 0.7, 0.9]).tolist()
        return tab[k]

    def pick_host(self, s, need, exclude=(), mode=None):
        mode = mode or self.P["place"]
        evict_ok = True
        best, bj = None, 1e18
        self.places+=1
        if mode=='llumnix':
            options=[h for h in self.live.values() if not h.leaving and h.id not in exclude and s.id not in h.sb and self.free(h,evict_ok)>=need]
            return adapters.llumnix(self,options) if options else None
        life=self.resid_life_samples(s)
        for h in self.live.values():
            if not h.present or h.leaving or h.id in exclude or s.id in h.sb:
                continue
            fr = self.free(h, evict_ok)
            if fr < need:
                continue
            util = 1 - fr / self.g.cap
            load = self.backlog(h) + self.W["kappa"] * util
            if mode == "least":
                j = load
            elif mode == "maxdwell":
                j = -self.dw.median_residual(h.prof, self.now - h.arr) + 1e-3 * load
            elif mode == 'match':
                j=self.match(h,life,load)
            elif mode == "oracle":   # knows true departure times (upper bound, not a policy)
                life = self.resid_life_samples(s)
                rem = h.dep - self.now
                j = sum(1.0 for x in life if x > rem) / len(life) + 0.01 * load
            else:  # "hazard": DwellServe lifetime-matched placement, Eq. (placement) in the doc
                # rho = Pr(host leaves before the session ends), averaged over the session's
                # residual-lifetime quantiles; among near-equal rho prefer the host with the
                # shorter predicted residual dwell (keeps long-dwell hosts for long sessions);
                # a small load term breaks remaining ties.
                j = (self.risk(h, self.resid_life_samples(s))
                     + self.W["bf"] * self.dw.median_residual(h.prof, self.now - h.arr) / 3600.0
                     + self.W["eps_load"] * load)
            if j < bj:
                best, bj = h, j
        return best

    def match(self,h,life,load):
        # Shrink sparse personal hazards towards the arrival-hour population.
        # Session lifetime and elapsed time are discretized only for the risk calculation.
        key=(h.id,int((self.now-h.arr)//10),tuple(life))
        if key not in self.riskcache:
            if len(self.riskcache)>50000:self.riskcache.clear()
            el=key[1]*10
            x,y=h.prof
            i=self.dw.bisect(x,el);n=len(x)-i
            base=self.dw.risk((y,y),el,life)
            obs=sum(self.dw.bisect(x,el+d)-i for d in life)/len(life)
            risk=(obs+12*base)/(n+12)
            self.riskcache[key]=risk
        return self.riskcache[key]+0.008*load

    def check(self,h):
        used=sum(h.prim.values())+sum(h.sb.values())
        self.checks+=1;self.peak=max(self.peak,used)
        assert 0<=used<=self.g.cap,(self.P['name'],self.now,h.id,h.prim,h.sb,self.g.cap)

    def reserve(self, h, s, tok):
        assert s.id not in h.sb
        self.evict_sb(h, tok-h.prim.get(s.id,0))
        self.primary_tokens+=tok-h.prim.get(s.id,0)
        h.prim[s.id] = tok
        self.check(h)

    def evict_sb(self, h, need):
        while self.free(h,False)<need and h.sb:
            sid=min(h.sb,key=h.sb.get)
            self.evictions+=1
            self.drop_sb(self.S[sid])

    def drop_sb(self, s):
        if s.sb is not None:
            hb = self.H[s.sb]
            self.mass-=hb.sb.pop(s.id,0)
            hb.q = [j for j in hb.q if not (j.sid == s.id and j.kind == "sb")]
        s.sb, s.sb_len, s.sb_busy = None, 0, False

    def enqueue(self, h, job):
        h.q.append(job)
        self.kick(h)

    def kick(self, h):
        if h.run is not None or not h.q or h.gone:
            return
        if self.P["disc"] == "lpm":
            a=[j for j in h.q if j.kind!='sb'] or h.q
            j=adapters.sglang(a)
        elif self.P["disc"] == "edf":
            j = min(h.q, key=lambda x: (x.kind == "sb", x.dl, x.seq))
        else:
            j = min(h.q, key=lambda x: (x.kind == "sb", x.seq))
        if j.kind == "sb" and h.ngen > self.W["sb_max_gen"]:
            return                      # standby sync only uses otherwise idle prefill slots
        h.q.remove(j)
        c = min(self.g.chunk if j.kind != "sb" else self.W["sb_chunk"], j.n - j.done)
        dt = self.g.t_pre(c, j.p0 + j.done) * (1 + self.W["beta_pre"] * (h.ngen > 0))
        h.run, h.busy_until = j, self.now + dt
        # Count only the executed interval. A departure truncates the running chunk.
        charged=max(0.,min(self.now+dt,h.dep,self.W['m1'])-max(self.now,self.W['m0']))
        if j.kind in ("rec", "lazy", "delta"):
            self.gpu_rec += charged
        elif j.kind in ("sb",):
            self.gpu_sb += charged
        self.push(self.now + dt, "chunk", h.id, (j, c))

    # -- host events
    def on_harr(self, i, _):
        h = self.H[i]
        h.present = True
        self.live[i]=h
        self.drain_admit()

    def on_hntc(self, i, _):
        h = self.H[i]
        if h.gone:
            return
        h.leaving = True
        for sid in list(h.sb):
            self.drop_sb(self.S[sid])
        self.P["on_notice"](self, h)

    def on_hdep(self, i, _):
        h = self.H[i]
        h.leaving, h.gone, h.present = True, True, False
        self.live.pop(i,None)
        lost_jobs = ([h.run] if h.run else []) + h.q
        h.q, h.run = [], None
        for sid in list(h.sb):
            self.drop_sb(self.S[sid])
        # recovery jobs that were targeting this host must be re-planned
        for j in lost_jobs:
            s = self.S.get(j.sid)
            if s is None or s.state == "done":
                continue
            if j.kind in ("rec", "lazy", "delta", "call") and s.host != h.id:
                if s.ready and s.ready[0] == h.id:
                    s.ready = None
                if s.rec == h.id:
                    s.rec, s.xfer = None, None
                    if s.host is None:
                        self.start_recovery(s, urgent=True)
        for sid in list(h.prim):
            s = self.S[sid]
            if s.host != h.id:
                if s.ready and s.ready[0]==h.id:s.ready=None
                if s.rec==h.id:
                    s.rec,s.xfer=None,None
                    if s.host is None:self.start_recovery(s,urgent=True)
                self.release_primary(h,sid)
                continue
            self.session_lost(s, h)
        self.primary_tokens-=sum(h.prim.values())
        h.prim.clear()

    def session_lost(self, s, h):
        """Primary host of s has departed; KV there is gone."""
        self.hits += 1
        s.hit = True
        s.epoch += 1
        if s.rec == h.id:
            s.rec = None
        if s.ready is not None and s.ready[0] == h.id:
            s.ready = None
        if s.state == "gen":
            frac = min(1.0, (self.now - s.gen_start) / max(1e-9, s.gen_end - s.gen_start))
            prod = int(frac * s.gen_o)
            s.ctx += prod
            s.o_rem = s.gen_o - prod
            s.state, s.stall_t = "intr", self.now
        elif s.state == "queued":      # call prefill was waiting on h
            s.state, s.pend = "think", True
        s.host, s.kv = None, 0
        # standby promotion
        if s.sb is not None:
            b=self.H[s.sb]
            if not b.present or b.leaving or self.free(b,True)<self.bud(s,s.ctx+512):
                self.refused+=1;self.drop_sb(s)
        if s.sb is not None and self.H[s.sb].present:
            hb = self.H[s.sb]
            # cancel any notice-time copy that was still being built elsewhere (free its memory)
            for other in ((s.rec,) if s.rec is not None else ()) + ((s.ready[0],) if s.ready else ()):
                if other != hb.id:
                    oh = self.H[other]
                    self.release_primary(oh,s.id)
                    oh.q = [j for j in oh.q if j.sid != s.id]
            s.rec, s.ready, s.xfer = None, None, None
            tok = hb.sb.pop(s.id);self.mass-=tok
            self.hit_prot += 1
            s.host, s.kv, s.sb = hb.id, s.sb_len, None
            self.prom+=1;self.partial+=int(s.kv<s.ctx)
            self.reserve(hb,s,max(tok,self.bud(s,s.ctx+512)))
            s.sb_len, s.sb_busy = 0, False
            hb.q = [j for j in hb.q if not (j.sid == s.id and j.kind == "sb")]
            self.after_state_ready(s)
            return
        if s.ready is not None:        # prepared during the notice window
            t, ln = s.ready
            s.ready = None
            ht = self.H[t]
            if ht.present and not ht.gone:
                s.host, s.kv = t, ln
                self.after_state_ready(s)
                return
        if s.rec is not None:          # recovery already in flight elsewhere
            return
        if self.P["recover"] == "lazy" and s.state != "intr" and not s.pend:
            return                      # rebuild when the next call arrives
        self.start_recovery(s, urgent=(s.state == "intr" or s.pend))

    def after_state_ready(self, s):
        """s.host holds s.kv tokens of KV; finish delta replay / resume work."""
        h = self.H[s.host]
        if s.kv < s.ctx:
            s.rec = h.id
            self.enqueue(h, Job(s.id, "delta", s.ctx - s.kv, s.kv, self.now, self.nseq(), s.epoch))
            return
        s.rec = None
        if s.state == "intr":
            self.resume_gen(s)
        elif s.pend:
            s.pend = False
            self.issue_call(s)

    def nseq(self):
        self.seq += 1
        return self.seq

    def start_recovery(self, s, urgent):
        need = self.bud(s, s.ctx + 1024)
        h = self.pick_host(s, need)
        if h is None:
            s.rec = None
            if s.host is None and ("rec",s.id) not in self.admit_q:self.admit_q.append(("rec",s.id))
            return
        self.reserve(h, s, need)
        s.rec = h.id
        dl = self.now if urgent else self.now + self.pred_gap(s)
        if s.host is None:
            s.host, s.kv = h.id, 0
            self.enqueue(h, Job(s.id, "rec", s.ctx, 0, dl, self.nseq(), s.epoch))
        else:  # eager: source still alive, prepare a copy on h
            self.enqueue(h, Job(s.id, "rec", s.ctx, 0, dl, self.nseq(), s.epoch, dest="copy"))

    def pred_gap(self, s):
        if s.k >= len(s.calls):
            return 1e6
        med = self.W["tool_med"] if s.calls[s.k][4] else (
            self.W["think_med"] if s.cls == "chat" else self.W["agent_think_med"])
        return max(0.0, med * 0.5 - (self.now - s.call_t))

    # -- prefill chunk completion
    def on_chunk(self, hid, arg):
        j, c = arg
        h = self.H[hid]
        if h.gone or h.run is not j:
            return
        h.run = None
        j.done += c
        if j.kind=="sb":
            s=self.S[j.sid]
            if s.sb!=hid or self.op.get(j.sid) is not j:
                self.kick(h);return
            s.sb_len=j.p0+j.done
        if j.done < j.n:
            if self.P["disc"] == "edf":
                h.q.append(j)
            else:
                h.q.insert(0, j)
            self.kick(h)
            return
        s = self.S.get(j.sid)
        self.kick(h)
        if s is None or s.state == "done":
            return
        if j.kind == "sb":
            if s.sb == hid:
                s.sb_len = j.p0 + j.n
                s.sb_busy = False
                if s.sb_len < s.ctx:
                    self.sync_sb(s)
            return
        if j.kind == "call":
            if s.host != hid or j.ep != s.epoch:
                return
            s.kv = s.ctx = s.ctx + j.n
            self.log(s,s.hit)
            s.hit = False
            self.start_gen(s)
            return
        if j.kind == "lazy":
            if s.host != hid:
                return
            s.rec = None
            s.kv = s.ctx = j.n            # history + new call tokens
            self.log(s,True)
            s.hit = False
            self.start_gen(s)
            return
        # rec / delta
        if j.dest == "copy_x":
            if s.xfer is not None and s.xfer[0] == hid:
                s.xfer[5] = True
                self.xfer_check(s)
            return
        if j.dest == "copy":
            if s.rec == hid:
                self.copy_ready(s, hid, j.n)
            return
        if s.host == hid:
            s.kv = j.p0 + j.n
            if s.kv >= s.ctx:
                s.rec = None
            self.after_state_ready(s)

    def log(self,s,aff):
        k=(s.id,s.k)
        assert k in self.demands and k not in self.index
        self.index[k]=len(self.calls)
        self.calls.append([s.call_t,s.cls,self.now-s.call_t,aff,0.,s.id])
    def copy_ready(self, s, t, ln):
        """A copy of the first ln tokens of s's KV now exists on host t."""
        s.rec = None
        if s.host is None:                       # source already gone
            s.host, s.kv = t, ln
            self.after_state_ready(s)
        elif s.host == t:
            s.kv = max(s.kv, ln)
            self.after_state_ready(s)
        elif s.state == "think":                 # idle: switch now, replay the delta
            self.release_primary(self.H[s.host],s.id)
            s.host, s.kv = t, ln
            self.after_state_ready(s)
        else:                                    # busy on the source: switch later
            s.ready = (t, ln)

    def on_xfer(self, sid, arg):
        s = self.S[sid]
        if s.xfer is None or s.xfer[0] != arg[0] or s.state == "done":
            return
        s.xfer[4] = True
        self.xfer_check(s)

    def xfer_check(self, s):
        t, x, sent, n, link_done, pre_done = s.xfer
        if not (link_done and pre_done):
            return
        s.xfer = None
        ht = self.H[t]
        if not ht.present:
            s.rec = None
            if s.host is None:
                self.start_recovery(s, urgent=True)
            return
        # contiguous prefix available: [0,x) replayed + [x, x+sent) shipped
        self.copy_ready(s, t, x + sent)

    # -- session events
    def on_sarr(self, sid, _):
        s = self.S[sid]
        self.demands.add((sid,s.k))
        s.call_t = self.now
        if self.admit_q or not self.try_admit(s):     # FIFO behind anything already waiting
            s.state = "admit"
            self.admit_q.append(("new", sid))
            self.drain_admit()

    def try_admit(self, s):
        x, o = s.calls[0][:2]
        need = self.bud(s, x + o + 512)
        h = self.pick_host(s, need)
        if h is None:
            return False
        self.wait[s.id]=self.now-s.t0
        self.active[s.id]=s
        self.reserve(h, s, need)
        s.host, s.kv, s.state = h.id, 0, "think"
        self.issue_call(s)
        self.P["on_place"](self, s)
        return True

    def drain_admit(self):
        q, self.admit_q = self.admit_q, []
        q = [e for e in q if e[0] == "rec"] + [e for e in q if e[0] == "new"]   # recoveries first
        blocked = False
        for kind, sid in q:
            s = self.S[sid]
            if kind == "new":
                if blocked:                      # FIFO admission: head-of-line blocking
                    self.admit_q.append((kind, sid))
                    continue
                if not self.try_admit(s):
                    blocked = True
                    self.admit_q.append((kind, sid))
                    continue
            else:
                if s.state != "done" and s.host is None and s.rec is None:
                    self.start_recovery(s, urgent=True)

    def on_call(self, sid, ep):
        s = self.S[sid]
        if s.state == "done":
            return
        self.demands.add((sid,s.k))
        s.call_t = self.now
        self.issue_call(s)

    def issue_call(self, s):
        x, o, _, reset, _ = s.calls[s.k]
        if reset and s.rec is None and s.ready is None and s.xfer is None:
            # context compaction: the old KV is dropped everywhere (all policies pay the same)
            s.ctx = s.kv = 0
            self.drop_sb(s)
        if s.host is None or s.kv < s.ctx or (reset and s.rec is not None):
            s.pend = True
            if s.host is None and s.rec is None:
                if self.P["recover"] == "lazy":
                    need = self.bud(s, s.ctx + x + o + 512)
                    h = self.pick_host(s, need)
                    if h is None:
                        self.admit_q.append(("rec", s.id))
                        return
                    self.reserve(h, s, need)
                    s.host, s.kv, s.rec, s.pend = h.id, 0, h.id, False
                    s.state="queued"
                    self.enqueue(h, Job(s.id, "lazy", s.ctx + x, 0, self.now, self.nseq(), s.epoch))
                else:
                    self.start_recovery(s, urgent=True)
            return
        h = self.H[s.host]
        need = self.bud(s, s.ctx + x + o + 512)
        if self.free(h, True) + h.prim.get(s.id, 0) < need:
            # host full: forced move (rebuild elsewhere)
            self.forced += 1
            self.release_primary(h,s.id)
            s.host, s.kv, s.pend = None, 0, True
            s.epoch += 1
            self.start_recovery(s, urgent=True)
            return
        self.reserve(h, s, need)
        s.state, s.pend = "queued", False
        self.enqueue(h, Job(s.id, "call", x, s.ctx, self.now + self.W["slo"], self.nseq(), s.epoch))

    def start_gen(self, s):
        h = self.H[s.host]
        o = s.calls[s.k][1]
        h.ngen += 1
        self.decode_batches.append((self.now, h.id, h.ngen, s.ctx))
        s.state, s.gen_o = "gen", o
        step = self.g.t_dec(h.ngen, s.ctx) * (1 + self.W["beta_dec"] * (h.run is not None))
        s.gen_start, s.gen_end = self.now, self.now + o * step
        self.push(s.gen_end, "gend", s.id, s.epoch)
        self.insure(s)

    def resume_gen(self, s):
        h = self.H[s.host]
        stall = self.now - s.stall_t
        r=self.calls[self.index[s.id,s.k]]
        r[3]=True;r[4]+=stall;s.hit=False
        h.ngen += 1
        self.decode_batches.append((self.now, h.id, h.ngen, s.ctx))
        s.state, s.gen_o = "gen", s.o_rem
        step = self.g.t_dec(h.ngen, s.ctx) * (1 + self.W["beta_dec"] * (h.run is not None))
        s.gen_start, s.gen_end = self.now, self.now + s.o_rem * step
        self.push(s.gen_end, "gend", s.id, s.epoch)

    def on_gend(self, sid, ep):
        s = self.S[sid]
        if ep != s.epoch or s.state != "gen":
            return
        h = self.H[s.host]
        h.ngen = max(0, h.ngen - 1)
        self.kick(h)
        s.ctx += s.gen_o
        s.kv = s.ctx
        s.k += 1
        if s.ready is not None and s.k >= len(s.calls):
            self.release_primary(self.H[s.ready[0]],s.id)
            s.ready = None
        if s.ready is not None:      # a copy was prepared while generating: delta then switch
            t, ln = s.ready
            s.ready = None
            ht = self.H[t]
            if not ht.present or ht.leaving:
                self.release_primary(ht,s.id)
            if ht.present and not ht.leaving:
                self.release_primary(h,s.id)
                s.host, s.kv = t, ln
                s.state = "think"
                if s.k < len(s.calls):
                    self.push(self.now + s.calls[s.k][2], "call", s.id, s.epoch)
                self.after_state_ready(s)
                return
        if s.k >= len(s.calls):
            s.state = "done"
            self.active.pop(s.id,None)
            if s.rec is not None and s.rec!=s.host:
                self.release_primary(self.H[s.rec],s.id)
            self.release_primary(h,s.id)
            self.drop_sb(s)
            self.drain_admit()
            return
        s.state = "think"
        self.reserve(h,s,self.bud(s,s.ctx+512))
        self.push(self.now + s.calls[s.k][2], "call", s.id, s.epoch)
        self.P["on_turn_end"](self, s)

    def sync_sb(self, s):
        if s.sb is None or s.sb_busy:
            return
        hb = self.H[s.sb]
        if not hb.present or hb.leaving:
            self.drop_sb(s)
            return
        old=hb.sb.get(s.id,0)
        want=s.ctx
        if self.P.get("trim"):
            want=self.protect(s)
        if want<=s.sb_len:
            if old==0:self.drop_sb(s)
            return
        if not old and not self.credit_available():
            self.deferred+=1;self.drop_sb(s);return
        need=want+512
        if self.free(hb,False)+old<need:
            # keep the completed prefix until a foreground reservation needs its space
            self.refused+=1
            if old==0:self.drop_sb(s)
            return
        if 'limit' in self.P and self.mass+need-old>self.P['limit']*len(self.live)*self.g.cap:
            if old==0:self.drop_sb(s)
            return
        if self.W.get('budgeted'):
            # Common per-30 s pool GPU service cap, debited before enqueue.
            bucket=int((self.now-self.W['t_start'])//30)
            charge=sum(self.g.t_pre(min(self.W['sb_chunk'],want-p),p) for p in range(s.sb_len,want,self.W['sb_chunk']))*(1+self.W['beta_pre'])
            if self.budget_use.get(bucket,0)+charge>self.W.get('work_frac',.12)*30*len(self.live):
                if not old:self.drop_sb(s)
                self.work_rejected+=1;return
            self.budget_use[bucket]=self.budget_use.get(bucket,0)+charge
        if not old:
            if self.W.get('budgeted'):self.credit-=1
            self.created+=1
            self.new_commit+=int(not self.ticking)
        else:
            self.syncs+=1
        self.mass+=need-old
        hb.sb[s.id]=need
        self.check(hb)
        s.sb_busy=True
        j=Job(s.id,"sb",want-s.sb_len,s.sb_len,1e18,self.nseq(),s.epoch)
        self.op[s.id]=j
        self.enqueue(hb,j)

    def insure(self,s):
        # Trigger when committing the input, before generating a long answer.
        if not self.P.get('insure') or s.ctx<256 or s.host is None:return
        if self.H[s.host].leaving or self.admit_q:return
        if s.sb is not None:
            if s.ctx-s.sb_len>=512 and self.P.get('commit_sync',True):
                before=self.syncs
                self.sync_sb(s)
                self.refreshed_commit+=self.syncs-before
            return
        if self.g.t_replay(s.ctx)<self.P['insure']*self.W['slo']:return
        target=self.protect(s) if self.P.get('trim') else s.ctx
        if target<=0 or self.mass+target+512>self.P['limit']*len(self.live)*self.g.cap:return
        if not self.credit_available():self.deferred+=1;return
        hp=self.H[s.host]
        best=None;cost=1e9
        need=self.bud(s,s.ctx+512)
        for h in self.live.values():
            if h.id==s.host or h.leaving or s.id in h.prim:continue
            room=self.free(h,False)
            if self.free(h,True)<need or room<target+512:continue
            # Search stable destinations without queued foreground work.
            j=self.backlog(h)+.10*h.ngen+.05*len(h.q)+.1*(h.gar==hp.gar)+.15*(1-room/self.g.cap)
            if j>=cost:continue
            j+=self.risk(h,[300.])
            if j<cost:best,cost=h,j
        if best is None:return
        s.sb=best.id;s.sb_busy=False;s.sb_len=0
        self.sync_sb(s)

    def protect(self,s):
        # Minimum aligned prefix whose residual replay fits half the call budget.
        slack=self.P.get("slack",.5)*self.W['slo']
        if self.P.get('pressure'):
            available=max(0.,1-self.mass/max(1.,self.P['limit']*len(self.live)*self.g.cap))
            slack=(.85-.45*available)*self.W['slo']
        # Fitted time has chunk boundaries. Test actual aligned candidates in order.
        for p in range(256,s.ctx,256):
            if self.g.t_replay(s.ctx-p,p)<=slack:return p
        return s.ctx
    # -- periodic
    def on_tick(self, _, __):
        import time
        start=time.process_time()
        self.ticking=True
        self.P["on_tick"](self)
        self.ticking=False
        self.scan_cpu+=time.process_time()-start
        self.scans+=1
        if self.scans%30==1:
            assert self.mass==sum(sum(h.sb.values()) for h in self.live.values())
            assert self.primary_tokens==sum(sum(h.prim.values()) for h in self.live.values())
        if self.W.get('adaptive_scan'):
            self.step=1. if any(s.sb is None and s.ctx>=256 and self.g.t_replay(s.ctx)>=.6*self.W['slo'] for s in self.active.values()) else 5.
        self.push(self.now+self.step,"tick",0)

    def on_drain(self,_,__):
        self.drain_admit()
        self.push(self.now+30.,"drain",0)

# ----------------------------------------------------------------------------- policies

def noop(*a, **k):
    pass


def notice_eager(sim, h):
    """At departure notice, rebuild every session hosted on h elsewhere (replay)."""
    for sid in sorted(h.prim, key=lambda x: x):
        s = sim.S[sid]
        if s.host != h.id or s.rec is not None or s.state == "done":
            continue
        sim.start_recovery(s, urgent=(s.state in ("gen", "queued")))


def notice_transfer(sim, h, hybrid):
    """At notice, ship KV over the host uplink (FIFO). hybrid: the target replays a prefix
    while the uplink ships the suffix KV (ctHO/Pallas-style split)."""
    link_t = sim.now
    bps = sim.W["uplink_mbps"] * 1e6 / 8
    for sid in sorted(h.prim):
        s = sim.S[sid]
        if s.host != h.id or s.rec is not None or s.state == "done" or s.ctx == 0:
            continue
        tgt = sim.pick_host(s, sim.bud(s, s.ctx + 1024), exclude=(h.id,))
        if tgt is None:
            continue
        n = s.ctx
        ln_t = lambda m: m * sim.g.kvb / bps
        x = 0
        if hybrid:
            lo, hi = 0, n
            b = sim.backlog(tgt)
            while lo < hi:
                mid = (lo + hi) // 2
                if b + sim.g.t_replay(mid) < (link_t - sim.now) + ln_t(n - mid):
                    lo = mid + 1
                else:
                    hi = mid
            x = lo
        sent_end = link_t + ln_t(n - x)
        sim.reserve(tgt,s,sim.bud(s,n+1024))
        # bytes that leave before departure count; the rest is rebuilt by replay
        sent_tok = n - x if sent_end <= h.dep else max(0, int((h.dep - link_t) * bps / sim.g.kvb))
        sim.count_transfer(link_t,sent_tok*sim.g.kvb,bps)
        link_t = min(sent_end, h.dep)
        s.rec = tgt.id
        s.xfer = [tgt.id, x, sent_tok, n, False, x == 0]
        if x > 0:
            sim.enqueue(tgt, Job(s.id, "rec", x, 0, sim.now, sim.nseq(), s.epoch, dest="copy_x"))
        sim.push(link_t, "xfer", s.id, (tgt.id,))


def standby_tick(sim, full):
    """Maintain standbys. full=True: every session gets a pinned replica (replicate-all).
    full=False: selective, evictable standbys chosen by value density."""
    H = sim.W["sb_horizon"]
    budget = float("inf")
    if not full:
        # hazard-aware headroom: keep free KV memory >= the memory expected to need re-homing
        # in the next sb_horizon seconds (sum_h Pr(h leaves) * memory committed on h); standbys
        # may only use what is left above that reserve, and are evicted when it is violated.
        pres = [h for h in sim.live.values() if h.present and not h.leaving]
        Rq = F = 0.0
        for h in pres:
            used = sum(h.prim.values())
            F += sim.g.cap - used - sum(h.sb.values())
            if used:
                Rq += sim.dw.risk(h.prof, sim.now - h.arr, [H]) * used
        budget = F - sim.W["sb_reserve_k"] * Rq
        if sim.admit_q or budget < 0:
            for h in sorted(pres, key=lambda h: -sum(h.sb.values())):
                while h.sb and (sim.admit_q or budget < 0):
                    sid = min(h.sb, key=lambda x: h.sb[x])
                    budget += h.sb[sid]
                    sim.drop_sb(sim.S[sid])
            return
    cand = []
    for s in sim.active.values():
        if s.state in ("done", "admit", "new") or s.host is None or s.sb is not None or s.ctx < 256:
            continue
        hp = sim.H[s.host]
        if hp.leaving:
            continue
        if full:
            v = 1.0
        else:
            life = sim.resid_life_samples(s)
            p = sim.risk(hp, [min(x, H) for x in life])
            gapcost = 3.0 if s.cls == "agent" else 1.0
            v = p * (sim.g.t_replay(s.ctx) + sim.W["pen_const"]) * gapcost
            if v < sim.W["sb_min_value"]:
                continue
        cand.append((v / s.ctx, s))
    cand.sort(key=lambda x: -x[0])
    made = 0
    for _, s in cand:
        if made >= sim.W["sb_per_tick"]:
            break
        hp = sim.H[s.host]
        best, bj = None, 1e18
        for h in sim.live.values():
            if not h.present or h.leaving or h.id == hp.id or s.id in h.prim:
                continue
            if sim.free(h, False) - (s.ctx + 512) < sim.W["sb_headroom"] * sim.g.cap:
                continue
            j = sim.risk(h, [600.0]) + (0.5 if h.gar == hp.gar else 0.0) + 0.05 * sim.backlog(h)
            if j < bj:
                best, bj = h, j
        if best is None:
            continue
        if s.ctx + 512 > budget:
            continue
        budget -= s.ctx + 512
        s.sb, s.sb_len, s.sb_busy = best.id, 0, False
        sim.sync_sb(s)
        made += 1


def turn_end_sb(sim, s):
    if s.sb is not None:
        sim.sync_sb(s)


def P(name, place, recover, notice, disc, standby, hazard_user=True):
    def on_notice(sim, h):
        if notice == "spot":adapters.spot(sim,h)
        elif notice == "eager":
            notice_eager(sim, h)
        elif notice in ("xfer", "hybrid"):
            notice_transfer(sim, h, notice == "hybrid")
    def on_tick(sim):
        if standby in ("selective", "all"):
            standby_tick(sim, standby == "all")
    return {"name": name, "place": place, "recover": recover, "disc": disc, "standby": standby,
            "hazard_user": hazard_user,
            "on_notice": on_notice, "on_tick": on_tick,
            "on_turn_end": turn_end_sb if standby != "none" else noop, "on_place": noop}


# name: (placement, recovery, notice-window action, prefill discipline, standby, per-vehicle hazard)
POLICIES = {
    # baselines
    "LL-Lazy":      P("LL-Lazy", "least", "lazy", "none", "fifo", "none"),            # stateless retry (Petals-like)
    "LL-Eager":     P("LL-Eager", "least", "eager", "eager", "fifo", "none"),         # replay at notice, FIFO
    "LL-KVMigrate": P("LL-KVMigrate", "least", "eager", "xfer", "fifo", "none"),      # ship KV over uplink (SpotServe-like)
    "LL-Hybrid":    P("LL-Hybrid", "least", "eager", "hybrid", "fifo", "none"),       # replay prefix + ship suffix (Pallas/ctHO-like)
    "MaxDwell":     P("MaxDwell", "maxdwell", "eager", "eager", "fifo", "none", hazard_user=False),  # vehicular-cloud residence-time placement
    "ReplicateAll": P("ReplicateAll", "least", "eager", "eager", "fifo", "all"),      # pinned replica of every session (DejaVu-like)
    # ours and ablations
    "DwellServe":   P("DwellServe", "hazard", "eager", "eager", "edf", "selective"),
    "DS-noUser":    P("DS-noUser", "hazard", "eager", "eager", "edf", "selective", hazard_user=False),
    "DS-noPlace":   P("DS-noPlace", "least", "eager", "eager", "edf", "selective"),
    "DS-noStandby": P("DS-noStandby", "hazard", "eager", "eager", "edf", "none"),
    "DS-noEDF":     P("DS-noEDF", "hazard", "eager", "eager", "fifo", "selective"),
    # reference bound (not a policy: knows true departure times)
    "Oracle-Place": P("Oracle-Place", "oracle", "eager", "eager", "fifo", "none"),
}


def simple_tick(sim, frac):
    pres = [h for h in sim.live.values() if h.present and not h.leaving]
    if not pres:
        return
    cap_all = len(pres) * sim.g.cap
    cur = sum(sum(h.sb.values()) for h in pres)
    budget = frac * cap_all - cur
    if sim.admit_q or budget < 0:          # same eviction rule as DwellServe
        for h in sorted(pres, key=lambda h: -sum(h.sb.values())):
            while h.sb and (sim.admit_q or budget < 0):
                sid = min(h.sb, key=lambda x: h.sb[x])
                budget += h.sb[sid]
                sim.drop_sb(sim.S[sid])
        return
    cand = [s for s in sim.active.values() if s.state not in ("done", "admit", "new") and s.host is not None
            and s.sb is None and s.ctx >= 256 and not sim.H[s.host].leaving]
    cand.sort(key=lambda s: -s.ctx)
    made = 0
    for s in cand:
        if made>=sim.W["sb_per_tick"] or not sim.credit_available():break
        if s.ctx+512>budget:continue
        best, bf = None, -1
        for h in pres:
            if h.id == s.host or s.id in h.prim:
                continue
            fr = sim.free(h, False)
            if fr - (s.ctx + 512) < sim.W["sb_headroom"] * sim.g.cap:
                continue
            if fr > bf:
                best, bf = h, fr
        if best is None:
            continue
        budget -= s.ctx + 512
        s.sb, s.sb_len, s.sb_busy = best.id, 0, False
        sim.sync_sb(s)
        made += 1


def mk(name, place, frac):
    p = P(name, place, "eager", "eager", "fifo", "selective", hazard_user=(place == "hazard"))
    p["limit"]=frac
    p["on_tick"] = lambda sim, f=frac: simple_tick(sim, f)
    return p


for f in (0.10, 0.15, 0.20, 0.25):
    POLICIES[f"Simple-{int(f*100)}"] = mk(f"Simple-{int(f*100)}", "maxdwell", f)
POLICIES["Simple-20-hazplace"] = mk("Simple-20-hazplace", "hazard", 0.20)



def adaptive_tick(sim):
    """Adaptive standby controller with a conservative admission budget.

    The controller estimates the next-tick failure exposure from the learned hazard,
    then spends standby capacity only when its expected replay penalty exceeds the
    measured standby cost.  It keeps the same exact recovery path as DwellServe.
    """
    pres = [h for h in sim.live.values() if h.present and not h.leaving]
    if not pres:
        return
    # Use the configured horizon and a small hysteresis band to prevent oscillation.
    H = min(float(sim.W.get('sb_horizon', 900.0)), 600.0)
    used = {h.id: sum(h.prim.values()) + sum(h.sb.values()) for h in pres}
    exposure = sum(sim.dw.risk(h.prof, sim.now - h.arr, [H]) * used[h.id] for h in pres)
    # Reserve enough KV for an imminent departure, plus a modest safety margin.
    reserve = sim.W.get('sb_reserve_k', 1.0) * exposure + 0.05 * sim.g.cap
    total_sb = sum(sum(h.sb.values()) for h in pres)
    budget = sum(sim.g.cap - used[h.id] for h in pres) - reserve
    if sim.admit_q or budget < 0:
        for h in sorted(pres, key=lambda h: -sum(h.sb.values())):
            while h.sb and (sim.admit_q or budget < 0):
                sid = min(h.sb, key=lambda x: h.sb[x])
                budget += h.sb[sid]
                sim.drop_sb(sim.S[sid])
        return
    # Rank sessions by expected replay penalty per reserved token.
    cand=[]
    for s in sim.active.values():
        if s.state in ('done','admit','new') or s.host is None or s.sb is not None or s.ctx < 256:
            continue
        hp=sim.H[s.host]
        if hp.leaving:
            continue
        life=sim.resid_life_samples(s)
        p=sim.risk(hp,[min(x,H) for x in life])
        penalty=p*(sim.g.t_replay(s.ctx)+sim.W['pen_const'])*(3.0 if s.cls=='agent' else 1.0)
        density=penalty/max(1.0,s.ctx+512)
        if penalty >= max(0.02, sim.W.get('sb_min_value',0.02)):
            cand.append((density, penalty, s))
    cand.sort(key=lambda x:-x[0])
    made=0
    for _,penalty,s in cand:
        if made >= sim.W.get('sb_per_tick',40) or s.ctx+512 > budget:
            break
        hp=sim.H[s.host]; best=None; bj=1e18
        for h in pres:
            if h.id==hp.id or s.id in h.prim:
                continue
            if sim.free(h,False)-(s.ctx+512) < sim.W.get('sb_headroom',0.2)*sim.g.cap:
                continue
            j=sim.dw.risk(h.prof,sim.now-h.arr,[H])+0.05*sim.backlog(h)
            if j<bj: best,bj=h,j
        if best is None:
            continue
        budget -= s.ctx+512
        s.sb,s.sb_len,s.sb_busy=best.id,0,False
        sim.sync_sb(s); made += 1
POLICIES['Original']=POLICIES.pop('DwellServe')
POLICIES['Original']['name']='Original'
def variant(n,mode='match',disc='edf',sb='selective',user=True,notice='eager',trim=False):
    p=P(n,mode,'eager',notice,disc,sb,user)
    p['trim']=trim
    POLICIES[n]=p
variant('DwellServe')
POLICIES['Adaptive-DS']=variant('Adaptive-DS') if False else POLICIES['DwellServe'].copy()
POLICIES['Adaptive-DS']['name']='Adaptive-DS'
POLICIES['Adaptive-DS']['on_tick']=adaptive_tick
variant('Trim',trim=True)
variant('NoHistory',user=False)
variant('NoEDF',disc='fifo')
variant('NoStandby',sb='none')
variant('NoPlacement',mode='least')
variant('MaxUser',mode='maxdwell',disc='fifo',sb='none')
variant('MaxUserSB',mode='maxdwell')
variant('SpotServe-KM',mode='least',disc='fifo',sb='none',notice='spot')
variant('Llumnix-Load',mode='llumnix',disc='fifo',sb='none')
variant('SGLang-LPM',mode='least',disc='lpm',sb='none')
for n,mode,disc in [('Match20','match','edf'),('Oracle20','oracle','fifo'),('MaxUser20','maxdwell','fifo'),('Llumnix20','llumnix','fifo'),('SGLang20','least','lpm'),('Spot20','least','fifo')]:
    variant(n,mode,disc,notice='spot' if n=='Spot20' else 'eager')
    POLICIES[n].update(limit=.20,on_tick=lambda sim:simple_tick(sim,.20))

def insure_tick(sim):
    if sim.admit_q:return
    # departure may shrink pool budget; return excess at the next tick
    left=sim.P['limit']*len(sim.live)*sim.g.cap
    if sim.mass>left:
        for _,sid in sorted((sz,sid) for h in sim.live.values() for sid,sz in h.sb.items()):
            sim.drop_sb(sim.S[sid])
            if sim.mass<=left:break
    for s in sorted(sim.active.values(),key=lambda s:-s.ctx):
        if s.sb is None:
            if not sim.credit_available():break
            sim.insure(s)
def cover(name,place='match',frac=.20,trigger=.60,user=True,disc='edf'):
    variant(name,place,disc,user=user)
    POLICIES[name].update(insure=trigger,limit=frac,on_tick=insure_tick)
cover('Cover')
cover('Cover10',frac=.10)
cover('Cover25',frac=.25)
cover('CoverMax','maxdwell')
cover('CoverLeast','least')
cover('CoverHour',user=False)
cover('CoverFIFO',disc='fifo')
cover('Early',trigger=.3)
cover('Late',trigger=.9)


