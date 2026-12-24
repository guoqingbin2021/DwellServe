"""Fit both critics from identical event records. Commit identities before reading outcomes."""

from hashlib import sha256
from dataclasses import dataclass, asdict
from learning import Critic, Episode, fit_reference
from protocol import version, fingerprint, attach
from evidence import Split, validate_split, paired
from controls import ARMS
from scheduler import require


def stream_id(episode):
    # Never materialize a list of every step or serialize an entire trace into one object.
    digest = sha256(fingerprint(asdict(episode.policy)).encode())
    for step in episode.steps:
        digest.update(fingerprint((step.x, step.anchor, asdict(step.outcome))).encode())
    digest.update(fingerprint(episode.bootstrap).encode())
    return digest.hexdigest()


def key(split):
    return {n: sorted(v) for n, v in asdict(split).items()}


@dataclass(frozen=True)
class TrainingBlock:
    source: str
    identities: Split
    episode: Episode


@dataclass(frozen=True)
class FrozenStudy:
    code: str
    fit_id: str
    blocks: tuple[str, ...]
    designation: str
    immediate: Critic
    long_term: Critic
    evaluation: Split

    def bind(self, spec, base, job_type, arm):
        require(
            self.code == version() and self.fit_id == spec.training_id,
            "fit or source revision mismatch",
        )
        model = {"v7": self.long_term, "one_step": self.immediate}.get(arm)
        return attach(spec, base, job_type, arm, model=model)

    def capture(self, spec, sim, block, policy_free_input, identities):
        require(
            block in self.blocks and type(identities) is Split, "undeclared block or identities"
        )
        raw = spec.capture(sim, block, policy_free_input)
        raw.outcome["identities"] = key(identities)
        return raw

    def inspect(self, records):
        records = tuple(records)
        for r in records:
            a = r.outcome["arm"]
            ident = r.outcome.get("identities", {})
            require(
                all(
                    ident.get(k) and set(ident[k]) <= getattr(self.evaluation, k)
                    for k in ("days", "tasks", "seeds")
                ),
                "evaluation sample outside frozen split",
            )
            model = {"v7": self.long_term, "one_step": self.immediate}.get(a)
            require(
                r.outcome["fit_id"] == self.fit_id and r.outcome["code_id"] == self.code,
                "records mix fitted studies or code",
            )
            require(
                r.outcome["weights"] == (fingerprint(asdict(model)) if model is not None else None),
                "wrong checkpoint for this arm",
            )
        for b in self.blocks:
            hashes = {fingerprint(r.outcome["identities"]) for r in records if r.block == b}
            require(len(hashes) == 1, "missing or unpaired evaluation identities")
        return paired(records, self.blocks, ARMS)

    def manifest(self):
        return dict(
            evaluation=key(self.evaluation),
            code=self.code,
            fit_id=self.fit_id,
            blocks=self.blocks,
            designation=self.designation,
            immediate=fingerprint(asdict(self.immediate)),
            long_term=fingerprint(asdict(self.long_term)),
        )


def fit_paired(
    data, train, validation, test, *, exposed, hazard_last_day, blind, blocks, step_size, sweeps
):
    """Use a declared split for one site. Validation/test outcomes are not function inputs."""
    exposed = frozenset(exposed)
    tag = validate_split(
        train, validation, test, exposed=exposed, hazard_last_day=hazard_last_day, blind=blind
    )
    data = tuple(data)
    blocks = tuple(blocks)
    require(
        data and len({b.source for b in data}) == len(data), "no data or duplicate training run"
    )
    require(
        blocks
        and len(set(blocks)) == len(blocks)
        and all(isinstance(b, str) and b for b in blocks),
        "declare evaluation blocks",
    )
    digests = []
    for b in data:
        require(b.source and b.source not in blocks, "training run in evaluation")
        for label in ("days", "seeds", "tasks"):
            require(
                getattr(b.identities, label) <= getattr(train, label),
                "training provenance outside split",
            )
        require(isinstance(b.episode, Episode), "missing feedback")
        digests.append((b.source, key(b.identities), stream_id(b.episode)))
    settings = dict(half_life_us=None, learning_rate=step_size, iterations=sweeps)
    eps = tuple(b.episode for b in data)
    immediate = fit_reference(Critic(), eps, immediate=True, **settings)
    long_term = fit_reference(Critic(), eps, **settings)
    cfg = dict(
        training=digests,
        partitions=[key(x) for x in (train, validation, test)],
        settings=settings,
        designation=tag,
        last_hazard_day=hazard_last_day,
        exposed=sorted(exposed),
        blocks=blocks,
        code=version(),
        immediate=asdict(immediate),
        long_term=asdict(long_term),
    )
    return FrozenStudy(version(), fingerprint(cfg), blocks, tag, immediate, long_term, test)
