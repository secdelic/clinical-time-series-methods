"""Synthetic intermittent assays. First large increase from an external baseline."""
from clinical_dynamic_risk.evaluation import (
    prepare, compare_refresh, bootstrap_refresh, Event, Window, Fixed, Budget, replay, bootstrap_replay
)

# Artificial assay units. A single rise to 1.6 times baseline defines the toy event.
# Negative windows require an end-of-window assay. Missing tests remain unknown.
assays = [{24:1.8}, {24:1.1, 36:1.2, 48:1.9}, {24:1.1, 36:1.3, 60:1.0},
          {24:1.1, 60:1.7}, {24:1.0, 36:1.1}, {24:1.1, 36:1.2, 60:1.1}]
probs = [(.3,.6,None), (.5,.4,.7), (.5,.5,.5), (.4,.6,.8), (.3,.2,.2), (None,.7,.3)]
records, refs, events = [], [], []
for i, labs in enumerate(assays):
    identity = dict(subject=f"x{i}", admission=f"a{i}", course=f"c{i}", split=f"v{i%2}")
    onset = min((t for t, v in labs.items() if v >= 1.6*1.0), default=None)
    if onset is not None:
        events.append(Event(identity["course"], f"rise-{i}", onset, True))
    if probs[i][0] is not None:
        refs.append(dict(**identity, hour=0, ready=0, risk=probs[i][0]))
    for t, p in zip([0,12,36], probs[i], strict=True):
        positive = onset is not None and t < onset <= t+24
        active = onset is None or t < onset
        known = active and (positive or t+24 in labs)
        records.append(dict(**identity, hospital_group=f"site{i//2}", sample=f"{i}-{t}",
                            hour=t, risk=p, ready=t if p is not None else None,
                            rise=int(positive) if known else None, eligible=True, issued=p is not None,
                            observed=known, evaluable=known, exit_visible=onset))

base_map = dict(patient="subject", stay="admission", episode="course", fold="split",
                time="hour", visible="ready", score="risk")
panel = prepare(records, columns=dict(**base_map, key="sample", outcome="rise",
                                    component="hospital_group"),
                baselines=refs, baseline_columns=base_map)
window = Window("h", 24, False, True, 18, 12, "first", "reject")
paired = compare_refresh(panel, times=[12,36])
assert [row["n"] for row in paired["by_time"]] == [4,3]
print("Synthetic renal deterioration", paired)
for unit in ("patient", "stay", "component"):
    print(unit, bootstrap_refresh(panel, times=[12,36], unit=unit, draws=100,
                                  seed=41)["weighted"]["delta_auc"])
for rule in (Fixed(.5, "include"), Budget(.3, "whole")):
    for policy in ("initial", "carry", "refresh"):
        print(policy, replay(panel, events, policy=policy, window=window, rule=rule))
    print(bootstrap_replay(panel, events, window=window, policy="refresh", reference="carry",
                           rule=rule, unit="component", seed=41, draws=100)["delta"]["early_recall"])
