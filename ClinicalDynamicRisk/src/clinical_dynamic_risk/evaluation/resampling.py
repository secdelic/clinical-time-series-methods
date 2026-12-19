"""Whole-cluster multiplicities shared across arms and all elapsed times."""
from collections import Counter
from random import Random

import numpy as np

from .._integrity import require
from .opportunities import _number


def _draws(panel, unit, draws, seed):
    require(unit in ("patient", "stay", "component"), "invalid sampling unit")
    require(type(draws) is int and draws > 0 and type(seed) is int, "invalid draws or seed")
    groups = {getattr(r, unit) for r in panel}
    require(None not in groups and len(groups) >= 2, "need at least two identified clusters")
    ids = sorted(groups)
    rng = Random(seed)
    for _ in range(draws):
        yield Counter(ids[rng.randrange(len(ids))] for _ in ids)


def _interval(values, confidence):
    require(_number(confidence) and 0 < confidence < 1, "invalid confidence")
    good = [v for v in values if v is not None]
    alpha = (1 - confidence) / 2
    lo, hi = map(float, np.quantile(good, [alpha, 1-alpha], method="linear")) if good else (None, None)
    return dict(valid=len(good), invalid=len(values)-len(good), lower=lo, upper=hi,
                errors={"undefined": len(values)-len(good)} if len(good) < len(values) else {})


def _scope(panel, unit, draws, seed, confidence):
    return dict(unit=unit, clusters=len({getattr(r, unit) for r in panel}), draws=draws,
                seed=seed, confidence=confidence, scope="fixed predictions, no refitting")
