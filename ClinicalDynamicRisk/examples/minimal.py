"""Synthetic probabilities, no model training."""
from clinical_dynamic_risk.evaluation import prepare, compare_refresh

scores = [(0.5, 0.8, 1), (0.5, 0.2, 0)]
rows = []
for i, (old, new, y) in enumerate(scores):
    identity = dict(patient=f"p{i}", stay=f"s{i}", episode=f"e{i}", fold=f"f{i}")
    rows.append(dict(**identity, time=1, visible=1, key=f"k{i}", score=new,
                     eligible=True, issued=True, observed=True, evaluable=True, outcome=y,
                     reference=dict(**identity, score=old, time=0, visible=0)))
result = compare_refresh(prepare(rows))
assert result["weighted_delta_auc"] == 0.5
print(result)
