"""Validated external scores. Times are elapsed within an episode, in caller units."""
from dataclasses import dataclass, fields
from math import isfinite

from .._contract import _identifier
from .._integrity import require


def _number(x):
    return type(x) in (float, int) and isfinite(x)


def _id(x):
    require(type(x) is str, "string ID required")
    return _identifier({"id": x}, "id")


@dataclass(frozen=True)
class Reference:
    patient: str
    stay: str
    episode: str
    fold: str
    time: float
    score: float | None
    visible: float | None


@dataclass(frozen=True)
class _Row:
    patient: str
    stay: str
    episode: str
    fold: str
    key: str
    time: float
    score: float | None
    visible: float | None
    outcome: int | None
    eligible: bool
    issued: bool
    observed: bool
    evaluable: bool
    component: str | None = None
    exit_visible: float | None = None
    reference: Reference | None = None

    @property
    def active(self):
        return self.eligible and (self.exit_visible is None or self.time < self.exit_visible)


def _reader(cls, mapping):
    names = {f.name: f.name for f in fields(cls)}
    if mapping is not None:
        require(set(mapping) <= names.keys(), "unknown column role")
        names.update(mapping)
    require(len(set(names.values())) == len(names), "aliased columns")
    return lambda raw: {k: raw[v] for k, v in names.items() if v in raw}


def _score(r):
    require(_number(r.time), "invalid time")
    if r.score is not None:
        require(_number(r.score) and _number(r.visible) and r.visible <= r.time,
                "invalid score or future information")
    else:
        require(r.visible is None, "missing score requires null visibility")


def prepare(rows, *, columns=None, baselines=None, baseline_columns=None):
    """Bind one optional reference per episode from a long table or inline mapping."""
    read = _reader(_Row, columns)
    base = _reader(Reference, baseline_columns)
    refs, patients, stays, episodes, components = {}, {}, {}, {}, {}
    keys, slots, exits = set(), set(), {}
    result = []

    def identity(r):
        for value in (r.patient, r.stay, r.episode, r.fold):
            _id(value)
        require(patients.setdefault(r.patient, r.fold) == r.fold, "patient crosses folds")
        require(stays.setdefault(r.stay, r.patient) == r.patient, "stay crosses patients")
        require(episodes.setdefault(r.episode, r.stay) == r.stay, "episode crosses stays")
        _score(r)

    if baselines is not None:
        for raw in baselines:
            ref = Reference(**base(raw))
            identity(ref)
            require(ref.episode not in refs, "duplicate baseline")
            refs[ref.episode] = ref

    for raw in rows:
        values = read(raw)
        embedded = values.pop("reference", None)
        if embedded is not None:
            require(baselines is None, "multiple reference sources")
            ref = embedded if isinstance(embedded, Reference) else Reference(**base(embedded))
            identity(ref)
            require(refs.setdefault(ref.episode, ref) == ref, "inconsistent baseline")
        else:
            ref = refs.get(values["episode"]) if baselines is not None else None
        r = _Row(**values, reference=ref)
        identity(r)
        _id(r.key)
        require(r.key not in keys and (r.episode, r.time) not in slots, "duplicate opportunity")
        keys.add(r.key)
        slots.add((r.episode, r.time))
        if r.component is not None:
            _id(r.component)
        require(components.setdefault(r.patient, r.component) == r.component,
                "patient crosses site components")
        require(all(type(x) is bool for x in (r.issued, r.eligible, r.observed, r.evaluable)),
                "boolean flags required")
        require((r.observed and type(r.outcome) is int and r.outcome in (0, 1))
                or (not r.observed and r.outcome is None), "observation/outcome mismatch")
        require(not r.evaluable or r.observed, "unknown outcome cannot be evaluated")
        require(r.exit_visible is None or _number(r.exit_visible), "invalid exit visibility")
        require(exits.setdefault(r.episode, r.exit_visible) == r.exit_visible,
                "inconsistent exit visibility")
        if ref is not None:
            require(ref.episode == r.episode and ref.time <= r.time, "cross-episode or later baseline")
        result.append(r)
    if baselines is None:
        require(all(r.reference == refs.get(r.episode) for r in result),
                "incomplete inline reference within episode")
    return tuple(sorted(result, key=lambda r: (r.episode, r.time)))
