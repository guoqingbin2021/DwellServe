"""Local historical development only. No cloud APIs or approval path.
Usage: python -B paired.py plan | train | evaluate
"""

import os, sys, json, csv, datetime, hashlib, random, time, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
HOME = Path(__file__).resolve().parent
DATA = HOME.parent / "v5/datasets"
CODE = HOME.parent / "v5/source_v4"
OUT = HOME / "local"
import numpy as np
from anytime import Search
from reserve import Conserved
from scheduler import require
from learning import Critic, fit_reference
from protocol import Protocol, attach, fingerprint, AgentCapacity
from envelope import Slack
from hybrid import Limits

from study import stream_id


def files():
    return {
        str(p.relative_to(HOME.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(
            list(HOME.glob("*.py"))
            + list(CODE.glob("*.py"))
            + [
                DATA / n
                for n in ("8B.json", "jpl.csv", "caltech.csv", "agent.json", "upstream.json")
            ]
        )
    }


def load(p):
    return json.loads(p.read_bytes())


def write(p, x):
    with p.open("x", encoding="utf-8") as f:
        json.dump(x, f, ensure_ascii=False, indent=2, allow_nan=False)


def records(site):
    with (DATA / (site + ".csv")).open() as f:
        return [
            (r["day"], int(r["start"]), int(r["end"]), r["group"])
            for r in csv.DictReader(f)
            if datetime.date.fromisoformat(r["day"]).weekday() < 5
        ]


def engine():
    sys.path.insert(0, str(CODE))
    prev = Path.cwd()
    try:
        import engine as E
        import run as R

        return E, R
    finally:
        os.chdir(prev)
        sys.path.pop(0)


def requests(bank, rng, w):
    src = bank[int(rng.integers(len(bank)))]
    ctx = 0
    out = []
    for k, (x, o) in enumerate(src):
        gap = float(np.clip(rng.lognormal(np.log(w["tool_med"]), 0.7), 0.5, 120)) if k else 0.0
        cap = w["agent_ctx_cap"]
        allowance = cap // 4
        o = min(o, allowance)
        reset = ctx + x + allowance > cap and k > 0
        if reset:
            ctx = 0
            x += w["agent_summary"]
        x = min(x, cap - allowance)
        out.append((x, o, gap, reset, k > 0))
        ctx += x + o
    return out


def shocks(seed, slots, group):
    # Fixed exogenous process, not an empirical trace. Each slot returns after 15s.
    rng = random.Random(seed)
    out = []
    for block in range(slots // group):
        cuts = [rng.randrange(lo, hi) for lo, hi in ((240, 480), (570, 810), (900, 1140))]
        for _ in range(group):
            start = 0
            for t in cuts + [7200]:
                out.append((block, float(start), float(t), start // 60, ""))
                start = t + 15
    return out


def make_data(cfg, phase, job):
    E, R = engine()
    site, day, seed = job["site"], job["day"], job["seed"]
    hist = []
    hosts = []
    stress = site == "synthetic"
    if stress:
        hosts = shocks(seed, job["slots"], job["group_size"])
        hist = [
            (a, (b - t) / 60, u)
            for k in range(20, 30)
            for _, t, b, a, u in shocks(k, 16, 1)
            if b < 7200
        ]
        start, end = 0, 1200
    else:
        for d, a, b, u in records(site):
            if d < cfg["risk_history_before"]:
                hist.append((a, b - a, u))
            if d == day:
                hosts.append((0, float(a * 60), float(b * 60), a, u))
        start = cfg["arrival_s"]
        end = start + cfg["window_s"]
    dw = E.DwellModel(hist)
    w = dict(
        R.DEFAULT_W,
        agent_frac=1,
        trace="agent",
        t_arr0=start,
        t_arr1=end,
        m0=start,
        m1=end,
        slo=cfg["latency_s"],
        t_start=0 if stress else R.DEFAULT_W["t_start"],
        t_end=7199 if stress else cfg["drain_end_s"],
        notice_zero=cfg["notice_zero"],
        profile=cfg["profile"],
        budgeted=True,
        work_frac=job["work_frac"],
        tick=30,
    )
    g = E.GPU(str(DATA / (cfg["profile"] + ".json")), w["cap_tokens"])
    all_tasks = load(DATA / "agent.json")

    def subset(group):
        keys = set(cfg["sections"][group]["task_keys"])
        return [x for h, x in all_tasks if h in keys]

    bank = subset(phase)
    rows = subset("train")
    r = np.random.default_rng(70113)
    ds = [
        sum(gap + o * g.t_dec(1, 4096) + g.t_replay(x) for x, o, gap, *_ in requests(rows, r, w))
        for _ in range(256)
    ]
    dur = {"agent": np.sort(ds)}
    rng = np.random.default_rng(seed + 2000)
    # Causal, piecewise-constant intensity at the start of each five-minute interval.
    tasks = []
    for t0 in range(start, end, 300):
        t = t0
        pres = sum(a <= t0 < b for _, a, b, _, _ in hosts)
        if pres == 0:
            continue
        while True:
            t += float(rng.exponential(1 / (0.003849017453542952 * pres)))
            if t >= min(t0 + 300, end):
                break
            tasks.append((t, requests(bank, rng, w)))
    require(len(tasks) > 0, "empty offered block")
    return E, R, g, hosts, dw, dur, w, tasks


def old_timer(E):
    # Equivalent trigger and ranking to the original 8B ShortTick.
    class Original(AgentCapacity, E.Sim):
        def insure(self, s):
            if not self.ticking and s.sb is None:
                return
            return super().insure(s)

    def scan(sim):
        if sim.admit_q:
            return
        left = sim.P["limit"] * len(sim.live) * sim.g.cap
        if sim.mass > left:
            for _, sid in sorted((sz, sid) for h in sim.live.values() for sid, sz in h.sb.items()):
                sim.drop_sb(sim.S[sid])
                if sim.mass <= left:
                    break
        for s in sorted(sim.active.values(), key=lambda s: s.ctx):
            if s.sb is None:
                if not sim.credit_available():
                    break
                sim.insure(s)

    E.cover("external1")
    return Original, dict(E.POLICIES["external1"], on_tick=scan, trim=False)


def sample(arg, experiment=None):
    phase, job, arm = arg
    cfg = load(OUT / "plan.json")
    t0 = time.perf_counter()
    E, R, g, hosts, dw, dur, w, tasks = make_data(cfg, phase, job)
    fit_id = "collection" if phase == "train" else fingerprint(load(OUT / "fit.json"))
    limits = Limits(states=cfg["max_states"], edges=cfg["max_edges"])
    spec = Protocol(
        tuple(Slack(*v) for v in cfg["intervals"]),
        cfg["risk_s"],
        cfg["memory_limit"],
        fit_id,
        fingerprint(cfg["hashes"]),
        window_us=cfg["window_us"],
        limits=limits,
    )
    if arm == "external1":
        cls, policy = old_timer(E)
        w["tick"] = 1
    else:
        raw = {"bank": "v6", "learned": "v7", "collect": "v7", "one": "one_step"}.get(arm, arm)
        model = Critic.load(OUT / (arm + ".json")) if arm in ("learned", "one") else None
        if model is not None:
            require(
                fingerprint(asdict(model)) == load(OUT / "fit.json")[arm], "checkpoint mismatch"
            )
        settings = dict(model=model)
        if arm == "collect":
            settings.update(training_seed=job["seed"] + 40000, explore_bp=cfg["explore_bp"])
        if arm in ("bank", "learned", "one", "collect"):
            folds = []
            if model is not None:
                for n in (0, 1):
                    tag = arm + "-split" + str(n)
                    part = Critic.load(OUT / (tag + ".json"))
                    require(
                        fingerprint(asdict(part)) == load(OUT / "fit.json")[tag],
                        "bad stability model",
                    )
                    folds.append(part)
            bank = Conserved(Search(cfg["max_states"], cfg["max_edges"]), limits, folds)

            class Wrapper:
                def __call__(self, bucket, snap, g, obs, q, sampled):
                    if arm == "collect" and sampled is None:
                        from controls import control

                        return control("v6", snap, g, limits=limits)
                    return bank.propose(bucket, snap, g, obs, model, sampled)

                commit = bank.commit
                audit = bank.audit

            settings.update(planner=Wrapper())
        policy = spec.policy(E, raw)
        if experiment is not None:
            settings['planner'] = experiment
        cls = attach(spec, E.Sim, E.Job, raw, **settings)
    sim = cls(g, hosts, dw, None, dur, policy, w, job["seed"])
    if experiment is not None:
        experiment.sim = sim
    digest = fingerprint([hosts, [h.ntc for h in sim.H], tasks])
    for k, (t, calls) in enumerate(tasks):
        sim.S[k] = E.Sess(k, "agent", calls, t)
        sim.push(t, "sarr", k)
    from temporal import calendar
    calendar(sim, experiment)
    sim.run(w["t_end"])
    metrics = R.metrics(sim, w)
    served = set(c[5] for c in sim.calls if w["m0"] <= c[0] < w["m1"])
    offered = set(sim.S)
    unfinished = {i for i, s in sim.S.items() if s.state != "done"}
    late = {c[5] for c in sim.calls if w["m0"] <= c[0] < w["m1"] and c[2] + c[4] > w["slo"]}
    missing = sim.demands - set(sim.index)
    ep = None
    if arm != "external1":
        proof = sim.verified_outcome
        require(
            metrics["bad"] == proof["disrupted"]
            and len(served) == proof["seen"]
            and abs(proof["executed_hours"] * 3600 - metrics["gpu_standby_s"]) < 0.00001,
            "ledger disagreement",
        )
        if phase == "train" and experiment is None:
            ep = sim.recorder.finish(sim.meter(w["t_end"]), terminal=True)
    record = dict(
        **job,
        phase=phase,
        arm=arm,
        digest=digest,
        fit_id=fit_id,
        profile=cfg["profile"],
        offered=len(offered),
        seen=metrics["seen"],
        seen_fingerprint=fingerprint(sorted(served)),
        D=metrics["bad"],
        H=metrics["gpu_standby_s"] / 3600,
        any_bad=len(late | unfinished),
        goodput=metrics["goodput_gpu_h"],
        unfinished=len(unfinished),
        missing=len(missing),
        peak=sim.peak,
        capacity=g.cap,
        choices=dict(getattr(sim, "choices", {})),
        details=dict(getattr(sim, "diag", {})),
        scan_s=metrics["scan_cpu_s"] + getattr(sim, "scan_cpu_ns", 0) / 1e9,
        offer_s=getattr(sim, "offer_cpu_ns", 0) / 1e9,
        runtime=time.perf_counter() - t0
    )
    return record, ep



