"""Event-time accounting. Feedback belongs to the interval AFTER the committed allocation.
There is one recorder per problem stream, not one per worker receiving the same system cost.
"""

from dataclasses import dataclass
from learning import Critic, Episode, Step, Outcome, features
from scheduler import natural, require


@dataclass(frozen=True)
class Meter:
    elapsed_us: int  # monotone timestamp relative to the start of the stream
    disrupted: int  # cumulative number of distinct, affected, late sessions
    executed_us: int  # cumulative integrated standby GPU-microseconds

    def __post_init__(self):
        require(
            all(natural(x) for x in (self.elapsed_us, self.disrupted, self.executed_us)),
            "invalid counters",
        )

    def delta(self, last):
        return Outcome(
            self.elapsed_us - last.elapsed_us,
            self.disrupted - last.disrupted,
            self.executed_us - last.executed_us,
        )


class Recorder:
    def __init__(self, policy):
        require(isinstance(policy, Critic), "missing frozen policy")
        self.policy = policy
        self.previous = None
        self.rows = []
        self.closed = False

    def _close(self, meter):
        require(not self.closed, "closed trajectory")
        if self.previous is not None:
            last, x, anchor = self.previous
            self.rows.append(Step(x, meter.delta(last), anchor))

    def commit(self, decision, obs, meter, policy):
        require(policy == self.policy and isinstance(meter, Meter), "behavior changed")
        x = features(decision.ticket, obs)
        self._close(meter)
        self.previous = (meter, x, features(decision.anchor, obs))

    def finish(self, meter, *, terminal):
        require(type(terminal) is bool and self.previous is not None, "invalid end of episode")
        if terminal:
            self._close(meter)
            tail = None
        else:
            # Stop at the decision boundary. Use the V6 allocation as the
            # action for bootstrapping. No imaginary zero cost for an unknown interval.
            require(meter == self.previous[0] and self.rows, "censor at a known next action")
            tail = self.previous[2]
        episode = Episode(self.policy, tuple(self.rows), tail)
        self.closed = True
        return episode
