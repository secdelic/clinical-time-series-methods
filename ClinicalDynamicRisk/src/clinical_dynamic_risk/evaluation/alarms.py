"""Replay externally specified prediction windows and events without fitting models."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from .._integrity import require
from .opportunities import _id, _number
from .resampling import _draws, _interval, _scope


@dataclass(frozen=True)
class Window:
    unit: str
    horizon: float
    left_closed: bool
    right_closed: bool
    silence: float
    minimum_lead: float
    matching: str
    event_ties: str

    def __post_init__(self):
        _id(self.unit)
        require(_number(self.horizon) and self.horizon > 0 and
                all(_number(x) and x >= 0 for x in (self.silence, self.minimum_lead)),
                "invalid window")
        require(type(self.left_closed) is bool and type(self.right_closed) is bool,
                "specify both endpoints")
        require(self.matching == "first" and self.event_ties in ("key", "reject"),
                "unsupported event matching rule")

    def contains(self, lead):
        return ((lead >= 0 if self.left_closed else lead > 0) and
                (lead <= self.horizon if self.right_closed else lead < self.horizon))


@dataclass(frozen=True)
class Event:
    episode: str
    key: str
    time: float
    matchable: bool

    def __post_init__(self):
        _id(self.episode)
        _id(self.key)
        require(_number(self.time) and type(self.matchable) is bool, "invalid event")


@dataclass(frozen=True)
class Fixed:
    """A precommitted training-side cutoff, optionally keyed by fold."""
    threshold: float | Mapping[str, float]
    ties: str

    def __post_init__(self):
        values = self.threshold.values() if isinstance(self.threshold, Mapping) else [self.threshold]
        require(self.ties in ("include", "exclude") and all(_number(x) for x in values),
                "invalid fixed rule")


@dataclass(frozen=True)
class Budget:
    """Retrospective maximum alerts per eligible opportunity after silence."""
    fraction: float
    ties: str

    def __post_init__(self):
        require(_number(self.fraction) and 0 <= self.fraction <= 1 and self.ties == "whole",
                "invalid retrospective budget")


def _schedule(panel, policy):
    require(policy in ("initial", "carry", "refresh"), "invalid policy")
    ready = []
    for r in panel:
        if not r.active or not r.issued:
            continue
        if policy == "refresh":
            score = r.score
        else:
            if r.reference is None or (policy == "initial" and r.time != r.reference.time):
                continue
            score = r.reference.score
        if score is not None:
            ready.append((r, score))
    return ready


def _silence(candidates, delay):
    last = {}
    for r in candidates:
        if r.episode not in last or r.time-last[r.episode] >= delay:
            yield r
            last[r.episode] = r.time


def _select(ready, rule, delay, denominator, weight):
    if isinstance(rule, Fixed):
        def passes(r, score):
            cut = rule.threshold
            if isinstance(cut, Mapping):
                require(r.fold in cut, "missing fold cutoff")
                cut = cut[r.fold]
            return score >= cut if rule.ties == "include" else score > cut
        raw = [r for r, score in ready if passes(r, score)]
    else:
        require(isinstance(rule, Budget), "specify Fixed or Budget")
        # Greedy earliest selection maximizes the number of separated alerts.
        # Adding candidates cannot lower this count. Search intact tie blocks,
        # then take the highest cutoff on the reachable plateau.
        scores = sorted({s for r, s in ready if weight(r)}, reverse=True)
        limit = int(Fraction(str(rule.fraction))*denominator)

        def selected(k):
            return [r for r, s in ready if k and s >= scores[k-1]]

        def burden(k):
            return sum(weight(r) for r in _silence(selected(k), delay))

        lo, hi = 0, len(scores)
        while lo < hi:
            mid = (lo+hi+1)//2
            if burden(mid) <= limit:
                lo = mid
            else:
                hi = mid-1
        best = burden(lo)
        lo, hi = 0, lo
        while lo < hi:
            mid = (lo+hi)//2
            if burden(mid) < best:
                lo = mid+1
            else:
                hi = mid
        raw = selected(lo)
    return raw, list(_silence(raw, delay))


def _relations(panel, events, window, links):
    owners = {r.episode: r for r in panel}
    rows = {r.key: r for r in panel}
    by_episode, by_key = defaultdict(list), {}
    for e in events:
        require(e.key not in by_key and e.episode in owners, "duplicate or foreign event")
        by_key[e.key] = e
        if e.matchable:
            by_episode[e.episode].append(e)
    if links is None:
        allowed = {r.key: [e for e in by_episode[r.episode] if window.contains(e.time-r.time)]
                   for r in panel}
    else:
        allowed = defaultdict(list)
        seen = set()
        for k, j in links:
            require(k in rows and j in by_key and (k, j) not in seen, "invalid event link")
            seen.add((k, j))
            r, e = rows[k], by_key[j]
            require(r.episode == e.episode and e.matchable and window.contains(e.time-r.time),
                    "inconsistent event link")
            allowed[k].append(e)
    for group in allowed.values():
        group.sort(key=lambda e: (e.time, e.key))
        if window.event_ties == "reject":
            require(len({e.time for e in group}) == len(group), "tied events")
    return owners, by_key, allowed


def _ratio(a, b):
    return a/b if b else None


def _evaluate(panel, relations, window, policy, rule, weight, detail):
    owners, events, allowed = relations
    eligible = sum(weight(r) for r in panel if r.active)
    ready = _schedule(panel, policy)
    candidates, alarms = _select(ready, rule, window.silence, eligible, weight)

    def count(rows):
        return sum(weight(r) for r in rows)

    def count_events(keys):
        return sum(weight(owners[events[k].episode]) for k in keys)

    covered = {e.key for r, _ in ready for e in allowed[r.key]}
    reachable = {allowed[r.key][0].key for r, _ in ready if allowed[r.key]}
    hits, stays = {}, {}
    matched = known = judged = 0
    for r in alarms:
        stays[r.stay] = r
        if r.observed:
            known += weight(r)
        if not r.evaluable:
            continue
        judged += weight(r)
        if allowed[r.key]:
            e = allowed[r.key][0]
            matched += weight(r)
            hits.setdefault(e.key, (r.key, e.time-r.time))

    # Deduplicate within the original episode, then count independent identical
    # copies. All links, silence and ownership are episode-local.
    total = count(alarms)
    den = count_events(k for k, e in events.items() if e.matchable)
    n_hit = count_events(hits)
    early = count_events(k for k, (_, lead) in hits.items() if lead >= window.minimum_lead)
    raw = count(candidates)
    result = dict(policy=policy, unit=window.unit, minimum_lead=window.minimum_lead,
                  mode="retrospective_budget" if isinstance(rule, Budget) else "fixed",
                  eligible=eligible, issued=count(r for r, _ in ready),
                  raw=raw, suppressed=raw-total, alarms=total, burden=_ratio(total, eligible),
                  alarm_stays=count(stays.values()), additional_in_stay=total-count(stays.values()),
                  known=known, unknown=total-known, evaluable=judged, known_excluded=known-judged,
                  matched=matched, duplicates=matched-n_hit, hits=n_hit,
                  events=count_events(events), target_events=den, covered=count_events(covered),
                  matchable=count_events(reachable), recall=_ratio(n_hit, den),
                  precision=_ratio(n_hit, judged), window_precision=_ratio(matched, judged),
                  zero_lead=count_events(k for k, (_, lead) in hits.items() if lead == 0),
                  early_hits=early, early_recall=_ratio(early, den))
    if isinstance(rule, Budget):
        result["budget"] = rule.fraction
    if detail:
        result.update(issued_keys=[r.key for r, _ in ready], alarm_keys=[r.key for r in alarms],
                      first_hits=hits)
    return result


def replay(panel, events, *, window, policy, rule, links=None):
    """Replay in elapsed time. Only evaluable alerts receive event credit."""
    relations = _relations(panel, events, window, links)
    return _evaluate(panel, relations, window, policy, rule, lambda r: 1, True)


def bootstrap_replay(panel, events, *, window, policy, reference, rule, unit, draws, seed,
                     links=None, reference_rule=None, confidence=0.95, keep_draws=False):
    """Paired policy contrasts. Reselect the achievable budget in each arm and draw."""
    ref = rule if reference_rule is None else reference_rule
    require(type(rule) is type(ref), "cannot mix fixed and retrospective rules")
    relations = _relations(panel, events, window, links)
    metrics = ("burden", "recall", "early_recall", "precision", "hits", "duplicates")

    def contrast(weight):
        a = _evaluate(panel, relations, window, policy, rule, weight, False)
        b = _evaluate(panel, relations, window, reference, ref, weight, False)
        return {k: a[k]-b[k] if a[k] is not None and b[k] is not None else None for k in metrics}

    point = contrast(lambda r: 1)
    samples = {k: [] for k in metrics}
    for counts in _draws(panel, unit, draws, seed):
        delta = contrast(lambda r: counts[getattr(r, unit)])
        for k in metrics:
            samples[k].append(delta[k])
    summary = {k: dict(estimate=point[k], **_interval(samples[k], confidence)) for k in metrics}
    if keep_draws:
        for k in metrics:
            summary[k]["samples"] = samples[k]
    return dict(**_scope(panel, unit, draws, seed, confidence), policy=policy,
                reference=reference, budget_reselected=isinstance(rule, Budget), delta=summary)
