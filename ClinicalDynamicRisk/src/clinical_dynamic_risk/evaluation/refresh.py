"""Same-landmark refresh minus carry on a common evaluable population."""
from collections import Counter, defaultdict

import numpy as np

from .._integrity import require
from .opportunities import _number
from .resampling import _draws, _interval, _scope


def _reason(r):
    if not r.active:
        return "ineligible_or_exited"
    if not r.issued:
        return "not_issued"
    if not r.observed:
        return "unknown"
    if not r.evaluable:
        return "not_evaluable"
    if r.reference is None:
        return "no_baseline"
    if r.reference.score is None:
        return "missing_carry"
    if r.score is None:
        return "missing_refresh"
    return None


def _rank(scores):
    # Descending tie blocks. Reuse order across whole-cluster draws.
    _, inverse = np.unique(-np.asarray(scores, dtype=float), return_inverse=True)

    def evaluate(cases, controls, positive, negative):
        hits = np.bincount(inverse, weights=cases)
        misses = np.bincount(inverse, weights=controls)
        tp, fp = hits.cumsum(), misses.cumsum()
        wins = hits @ (negative - fp + 0.5 * misses)
        precision = np.divide(tp, tp+fp, out=np.zeros_like(tp), where=tp+fp > 0)
        return float(wins / (positive * negative)), float(hits @ precision / positive)
    return evaluate


def _groups(panel, times):
    if times is None:
        times = sorted({r.time for r in panel})
    times = list(times)
    require(all(_number(t) for t in times) and len(set(times)) == len(times), "invalid times")
    groups = {t: [] for t in times}
    excluded = defaultdict(Counter)
    for r in panel:
        if r.time in groups:
            reason = _reason(r)
            if reason:
                excluded[r.time][reason] += 1
            else:
                groups[r.time].append(r)
    return {t: (rows, dict(excluded[t]), np.array([r.outcome for r in rows], dtype=int),
                _rank([r.score for r in rows]), _rank([r.reference.score for r in rows]))
            for t, rows in groups.items()}


def _estimate(groups, unit=None, counts=None):
    table = []
    for t, (rows, excluded, y, refresh, carry) in groups.items():
        w = (np.ones(len(rows), dtype=int) if counts is None else
             np.fromiter((counts[getattr(r, unit)] for r in rows), dtype=int))
        cases = y*w
        pos, n = int(cases.sum()), int(w.sum())
        neg = n-pos
        pairs = pos*neg
        current = old = ap = old_ap = None
        if pairs:
            current, ap = refresh(cases, w-cases, pos, neg)
            old, old_ap = carry(cases, w-cases, pos, neg)
        item = dict(time=t, n=n, positive=pos, negative=neg, pairs=pairs,
                    status="ok" if pairs else ("single_class" if n else "empty"),
                    refresh_auc=current, carry_auc=old, refresh_ap=ap, carry_ap=old_ap,
                    delta_auc=current-old if pairs else None, delta_ap=ap-old_ap if pairs else None)
        if counts is None:
            item.update(total=n+sum(excluded.values()), unpaired=excluded)
        table.append(item)
    return table


def _weighted(table, field, weights=None):
    total = value = 0
    for r in table:
        w = r["pairs"] if weights is None else weights[r["time"]]
        if w:
            if r[field] is None:
                return None
            total += w
            value += w*r[field]
    return value/total if total else None


def compare_refresh(panel, *, times=None):
    """Evaluate fixed scores at the requested elapsed times, including empty cells."""
    table = _estimate(_groups(panel, times))
    pairs = sum(r["pairs"] for r in table)
    for r in table:
        r["weight"] = r["pairs"]/pairs if pairs else None
    return dict(by_time=table, common_n=sum(r["n"] for r in table), pairs=pairs,
                **{"weighted_"+k: _weighted(table, k)
                   for k in ("refresh_auc", "carry_auc", "delta_auc", "delta_ap")})


def bootstrap_refresh(panel, *, unit, draws, seed, confidence=0.95, times=None,
                      fixed_weights=None, keep_draws=False):
    """Percentiles conditional on supplied scores. Fixed weights default to point pair counts."""
    groups = _groups(panel, times)
    point = _estimate(groups)
    fixed = ({r["time"]: r["pairs"] for r in point} if fixed_weights is None
             else dict(fixed_weights))
    require(set(fixed) == set(groups) and all(_number(w) and w >= 0 for w in fixed.values())
            and (fixed_weights is None or sum(fixed.values()) > 0), "invalid fixed weights")
    metrics = ("delta_auc", "delta_ap")
    totals = {k: [] for k in metrics}
    sensitivity = {k: [] for k in metrics}
    cells = {t: {k: [] for k in metrics} for t in groups}
    for counts in _draws(panel, unit, draws, seed):
        table = _estimate(groups, unit, counts)
        for k in metrics:
            totals[k].append(_weighted(table, k))
            sensitivity[k].append(_weighted(table, k, fixed))
            for r in table:
                cells[r["time"]][k].append(r[k])

    def summary(samples, estimate):
        result = dict(estimate=estimate, **_interval(samples, confidence))
        if keep_draws:
            result["samples"] = samples
        return result

    return dict(**_scope(panel, unit, draws, seed, confidence), fixed_weights=fixed,
                by_time=[dict(time=r["time"], **{k: summary(cells[r["time"]][k], r[k])
                                                 for k in metrics}) for r in point],
                weighted={k: summary(totals[k], _weighted(point, k)) for k in metrics},
                fixed={k: summary(sensitivity[k], _weighted(point, k, fixed)) for k in metrics})
