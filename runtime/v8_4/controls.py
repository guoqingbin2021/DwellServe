"""Mechanism controls. Each arm uses the same standby worker, contract and short incumbent."""

from hybrid import Decision, decide, Limits, ErrorBound
from scheduler import certify, trace, trim, Result, require, ZERO
from worker import Ticket, compile_chain, short_reference

ARMS = ("short", "trim", "refill", "v6", "one_step", "v7")


def refill(jobs, reference, ref):
    # Remove unneeded tails, then admit successive useful segments in shortest-context
    # order. Keep the original obligations before adding any extra work.
    output = list(trim(jobs, reference, ref))
    cut = trace(jobs, output, ref.used)
    free = ref.used.slack(cut.used)
    for i, j in enumerate(jobs):
        k = cut.lengths[i]
        for top in sorted(set(j.need)):
            if top <= k or top > len(j.work):
                continue
            cost = ZERO
            for a in range(k, top):
                cost = cost.add(j.step(a))
            if not cost.fits(free):
                break
            free = free.slack(cost)
            output.extend([i] * (top - k))
            k = top
    return tuple(output)


def control(
    arm, snap, profile, obs=None, model=None, *, limits=Limits(), error=ErrorBound(), seed=None
):
    require(arm in ARMS, "unknown arm")
    require(seed is None or arm == "v7", "exploration outside training arm")
    if arm in ("v6", "one_step", "v7"):
        if arm == "v6":
            require(model is None, "V6 cannot receive learned weights")
        elif seed is None:
            require(
                model is not None and model.steps > 0,
                "an untrained deployment cannot be labelled as learned",
            )
        if model is not None and model.steps > 0:
            require(
                model.target == ("immediate" if arm == "one_step" else "reference"),
                "wrong value target",
            )
        return decide(snap, profile, obs, model, limits=limits, error=error, explore_seed=seed)
    require(model is None, "a simple control must not run the value layer")
    chains = tuple(compile_chain(snap, r, profile) for r in snap.requests)
    old = short_reference(snap, chains)
    jobs = tuple(c.job for c in chains)
    ref = trace(jobs, old, snap.free)
    if arm == "short":
        plan = old
    elif arm == "trim":
        plan = trim(jobs, old, ref)
    else:
        require(
            list(snap.requests) == sorted(snap.requests, key=lambda r: r.context),
            "refill expects the common ordered batch",
        )
        plan = refill(jobs, old, ref)
    before, after = certify(jobs, old, plan, snap.free)
    ticket = Ticket(
        snap, chains, old, Result(plan, before, after, False, 0, "specified control " + arm)
    )
    ticket.audit(profile)
    return Decision(ticket, ticket, "control-" + arm)
