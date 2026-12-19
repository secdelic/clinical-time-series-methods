"""Synthetic continuous monitoring. Recurrent low-pressure onsets after recovery."""
from clinical_dynamic_risk.evaluation import (
    prepare, compare_refresh, bootstrap_refresh, Event, Window, Fixed, Budget, replay, bootstrap_replay
)

# Elapsed minutes. Each low run begins at its first minute below this toy limit.
series = [(4, 10), (8,), (16,), (), (12,), (0,)]
scores = [(.7,.8,.8,.1), (.5,.6,.7,.2), (.5,.2,.3,.6),
          (.3,.4,.1,.1), (.4,.2,.5,.8), (.6,.7,.2,.1)]
rows, events, baseline = [], [], []
for i, (lows, probs) in enumerate(zip(series, scores, strict=True)):
    signal = [55 if t in lows or t-1 in lows else 78 for t in range(19)]
    onsets = [t for t, x in enumerate(signal) if x < 60 and (not t or signal[t-1] >= 60)]
    ident = dict(patient=f"p{i%5}", stay=f"s{i}", episode=f"e{i}", fold=f"f{i%5%2}")
    events.extend(Event(ident["episode"], f"low-{i}-{t}", t, True) for t in onsets)
    baseline.append(dict(**ident, time=0, visible=0, score=probs[0]))
    for t, p in zip([0, 4, 8, 12], probs, strict=True):
        known = (i,t) != (3,8)  # one recording gap
        y = int(any(t <= x <= t+6 for x in onsets)) if known else None
        rows.append(dict(**ident, component=f"g{i%5%3}", key=f"{i}/{t}", time=t, visible=t,
                         score=p, outcome=y, eligible=True, issued=True, observed=known, evaluable=known))

panel = prepare(rows, baselines=baseline)
window = Window("min", 6, True, True, 4, 2, "first", "key")
paired = compare_refresh(panel, times=[4,8,12])
assert paired["common_n"] == 17
print("Synthetic hypotension", paired)
for unit in ("patient", "stay", "component"):
    result = bootstrap_refresh(panel, times=[4,8,12], unit=unit, seed=37, draws=100)
    print(unit, result["weighted"]["delta_auc"])
for rule in (Fixed({"f0":.5, "f1":.6}, "include"), Budget(.25, "whole")):
    for policy in ("initial", "carry", "refresh"):
        summary = replay(panel, events, policy=policy, window=window, rule=rule)
        print(policy, summary)
    print(bootstrap_replay(panel, events, window=window, policy="refresh", reference="carry",
                           rule=rule, unit="patient", seed=37, draws=100)["delta"]["early_recall"])
