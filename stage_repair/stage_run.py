"""Run the frozen 24-case controller with the staged handoff branch."""
from contextlib import contextmanager
from pathlib import Path
import json

import rounds as base
import controlled
from staged_dp import install


@contextmanager
def stage_setup(job):
    with controlled.setup(job) as sim:
        install(sim)
        yield sim


def run_one(job, device=None):
    if device is None:
        device = base.Clock()
    holder = {}
    @contextmanager
    def captured_setup(j):
        with stage_setup(j) as sim:
            holder['sim'] = sim
            yield sim
    old = base.setup
    base.setup = captured_setup
    try:
        try:
            z = base.run(job, device)
        except Exception:
            sim = holder.get('sim')
            if sim is not None:
                print('STAGE_DEBUG', sim.stage_log, 'mass', sim.mass,
                      'ledger', {h.id: dict(h.sb) for h in sim.live.values()}, flush=True)
            raise
        z['stage_log'] = list(holder.get('sim').stage_log if holder.get('sim') else [])
        return z
    finally:
        base.setup = old


if __name__ == "__main__":
    import sys
    root = Path(__file__).resolve().parent / (sys.argv[1] if len(sys.argv) > 1 else "stage_dp")
    root.mkdir(exist_ok=True)
    for i, job in enumerate(base.schedule()):
        p = root / f"{i:02d}.json"
        if p.exists():
            continue
        z = run_one(job)
        p.write_text(json.dumps(z, separators=(",", ":")), encoding="utf8")
        print(i, job, len(z["loss"]), sum(1 for x in z["loss"].values() if x.get("pause") is not None and x["pause"] <= 1), flush=True)

