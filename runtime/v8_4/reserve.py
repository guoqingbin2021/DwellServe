"""Per-worker within-bucket conservative resource accounting. No pooled credit is created."""

from dataclasses import dataclass
from scheduler import ZERO, Resources, require
from hybrid import decide
from anytime import run


@dataclass(frozen=True)
class Account:
    reference: Resources = ZERO
    charged: Resources = ZERO

    @property
    def available(self):
        return self.reference.slack(self.charged)

    def advance(self, ref, used):
        out = Account(self.reference.add(ref), self.charged.add(used))
        require(out.charged.fits(out.reference), "borrowing from a future reference")
        return out


class Conserved:
    def __init__(self, search, limits, folds=()):
        self.search = search
        self.limits = limits
        self.folds = tuple(folds)
        self.accounts = {}
        self.revision = -1

    def account(self, bucket, snap):
        return self.accounts.get((bucket, snap.destination), Account())

    def propose(self, bucket, snap, profile, obs, model, explore):
        require(snap.revision > self.revision, "old event")
        baseline = decide(snap, profile, limits=self.limits).ticket
        return run(
            snap,
            profile,
            mode="pool",
            baseline=baseline,
            obs=obs,
            model=model,
            limits=self.limits,
            search=self.search,
            explore=explore,
            carry=self.account(bucket, snap).available,
            folds=self.folds,
        )

    def commit(self, bucket, choice):
        t = choice.ticket
        require(t.snapshot.revision > self.revision, "duplicate charge")
        require(
            t.snapshot == choice.anchor.snapshot and t.reference == choice.anchor.reference,
            "obligation changed at commit",
        )
        ref = t.result.incumbent.used
        used = t.result.chosen.used
        require(used.fits(t.snapshot.free), "pool overdraw")
        key = (bucket, t.snapshot.destination)
        self.accounts[key] = self.account(bucket, t.snapshot).advance(ref, used)
        self.revision = t.snapshot.revision

    def audit(self):
        a = b = ZERO
        for account in self.accounts.values():
            require(account.charged.fits(account.reference), "negative carry")
            a = a.add(account.reference)
            b = b.add(account.charged)
        return a, b
