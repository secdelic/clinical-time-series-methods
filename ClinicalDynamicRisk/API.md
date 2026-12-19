# Evaluating external predictions

Import from `clinical_dynamic_risk.evaluation`. All inputs are local Python objects. The functions perform no data discovery or training. Use native finite numbers, true Boolean flags and namespaced nonempty string IDs. Use integer ticks when exact boundaries matter. All times in one call share a unit and an episode-relative origin.

## Inputs

```python
from clinical_dynamic_risk.evaluation import (
    prepare, compare_refresh, bootstrap_refresh, Event, Window,
    Fixed, Budget, replay, bootstrap_replay
)

identity = dict(patient="p", stay="s", episode="e", fold="f")
baseline = dict(**identity, time=0, score=.4, visible=0)
row = dict(**identity, key="q", time=2, score=.7, visible=2,
           eligible=True, issued=True, observed=True, evaluable=True, outcome=1)
panel = prepare([row], baselines=[baseline])
point = compare_refresh(panel, times=[2])
events = [Event("e", "event-1", 5, True)]
window = Window(unit="h", horizon=4, left_closed=False, right_closed=True,
                silence=2, minimum_lead=1, matching="first", event_ties="key")
alerts = replay(panel, events, window=window, policy="refresh", rule=Fixed(.6, "include"))
assert alerts["first_hits"] == {"event-1": ("q", 3)}
```

This tiny input has a single class. See the two multi-cluster examples for interval estimation.

* `prepare(rows, columns=..., baselines=..., baseline_columns=...)` accepts iterables of dictionaries. Maps go from canonical field to actual column, e.g. `{"outcome":"rise"}`. Pass the returned tuple unchanged. A patient has one fold, a stay one patient and an episode one stay. Each opportunity key and each episode-time pair is unique. Optional `component` identifies a caller-supplied hospital or connected hospital group. Use one component for all sites bridged by the same patient. The caller constructs and audits these groups and the actual training splits.
* Supply one baseline per episode through the separate table, or repeat a consistent nested `reference` mapping or Reference on its rows. An absent reference remains absent. The caller supplies the reference time and score. It may precede the first evaluated time. Filter comparisons with `times` after binding. Score availability `visible` must be at or before its own decision. A missing score needs both score and visible set to None. The input producer is responsible for historical feature availability, cohort entry, at-risk eligibility, complete opportunity schedules, baseline issuance, training-only threshold selection, held-out prediction provenance and independent label construction.
* `eligible` and `issued` are decision-time eligibility and the common issuance flag before selecting a policy score. Optional `exit_visible` is the first time withdrawal is known, repeated on every row of the episode. An exit suppresses decisions from that instant. A new episode resets silence. Set observed=False, outcome=None and evaluable=False for unknown status. Observed outcomes are integer 0/1. Evaluable may exclude a known outcome. Neither observed nor evaluable controls issuance or silence.

## Paired ranking

`compare_refresh(panel, times=None)` includes all supplied times unless selected explicitly. Unpaired counts give the first applicable reason in order of ineligibility/exit, no issue, unknown, excluded, absent reference, missing carry, missing refresh. N counts jointly scored evaluable opportunities. Both arms use the current outcome. Ties earn half credit in AUROC. AP sums precision times recall increments after each complete descending score group. Both metrics are None in empty or single-class cells. Each eligible time gets weight proportional to positives times negatives. Weighted differences are refresh minus carry within time, with no cross-time pairs. The AP summary uses the same time weights. No calibration of carried scores is inferred.

`bootstrap_refresh(panel, times=[...], unit="patient", draws=..., seed=...)` resamples the full supplied cluster universe before time and evaluation filters. Unit is patient, stay or component. Stay-level sampling does not preserve dependence across stays. At least two clusters are required. The engine samples as many clusters as observed, with replacement, using sorted IDs and Python Random. Both arms share every multiplicity. Every draw recomputes class counts, metrics and pair weights. Fixed sensitivity uses original pair counts or a nonnegative `fixed_weights` mapping covering the requested times. Undefined positive-weight cells invalidate the fixed contrast. Linear percentile limits use valid replicates only. See valid, invalid and errors for each summary. Input errors raise immediately. Use `confidence` (default 0.95) and `keep_draws=True` for diagnostics. All intervals condition on supplied scores and exclude training and model selection variability. Few clusters or many invalid draws limit interpretation.

## Replay

* Provide one Event per unique key with episode, key, time and explicit matchable flag. Every event belongs to a supplied episode. The target denominator includes all events flagged True, even when unreachable. False excludes a target from matching and recall. Choose the event clock upstream. For additional confirmation or eligibility conditions, pass the complete allowed set of (opportunity key, event key) pairs as `links`. Omission allows all same-episode pairs inside the specified window. Empty links allow none. Duplicate, foreign or out-of-window links raise. Event links define credit independently of the ranking label. Ensure both definitions are consistent upstream.
* `initial` scores only the row at the supplied reference time, `carry` reuses its score, and `refresh` uses the current score. The latter can operate without a reference. For matched policy populations, preselect episodes with the required baseline. Missing scores suppress that policy's issue. Burden is alarms divided by all active opportunities, including those without a score. Issued counts only scored decisions. Report raw crossings, suppressed crossings, alarms, distinct alarm stays and additional alarms within stays separately.
* `Fixed(value, "include")` uses >=, while "exclude" uses >. A mapping supplies prelocked cutoffs by fold. `Budget(fraction, "whole")` is retrospective. It maximizes the attainable alarm count at or below the budget after silence, retaining complete tied groups and choosing the highest cutoff on plateaus. Zero alarms are feasible. No deployment cutoff is returned. Budgets can depend on later score distributions. Only fixed policies support prospective replay.
* Silence is greedy in episode time, measured from the last emitted alarm. Exactly reaching the delay permits the next alarm. Unknown and known-but-excluded alarms consume silence. Known plus unknown equals alarms. Only evaluable alarms receive credit. Covered counts distinct targets linked to any issued opportunity. Matchable counts distinct first choices before thresholding or label exclusions. The earliest linked target wins even if previously hit. Equal event times use lexical key order or reject, as specified. Further credits to that target are duplicates and never advance to another target. First hits map event key to (opportunity key, lead). Lead is event time minus issue time. Zero and inclusive minimum lead are reported. Recall and early recall divide unique hits by all targets. Precision divides unique hits by evaluable alarms, window precision counts repeats. Zero denominators yield None.
* `bootstrap_replay(panel, events, window=..., policy="refresh", reference="carry", rule=..., unit=..., draws=..., seed=...)` subtracts reference metrics within each draw. Optional reference_rule must have the same type. Budgets are reselected independently in both arms per draw. Within-episode deduplication precedes multiplicity weighting, equivalent to independent copies with separate episode and event identities. The interval conventions match bootstrap_refresh.

## Compatibility and scope

No model fitting, clinical outcome definitions, automatic censoring correction or threshold learning is provided by the new API. Check small examples before scaling up. Repeated budget searches can be expensive on large schedules.

## Optional graphics

Install the plotting extra. Import clinical_dynamic_risk.plotting only when needed. The default theme uses white paper, dark ink, distinct point shapes, line styles and hatch patterns. Use style() as a context manager for composite figures. Plot functions accept rows of mappings and return (figure, axes). Pass ax for an existing axes or size=(width, height) in inches for a new figure. Figure ownership stays with the caller. Release figures and any axes references after export. Close pyplot-managed figures explicitly.

Shared keywords include columns (canonical role to input column), labels (category to display name), order (explicit category or time order), missing (tuple of additional scalar missing markers), source, sample, threshold and title. None and NaN denote missing data. Time units are caller labels. Use only a single task, denominator definition, threshold type and target clock per series.

* forest accepts the by_time result of bootstrap_refresh or time, estimate, lower, upper. Choose metric="delta_auc" or "delta_ap" and the corresponding xlabel. Supply interval text with the actual coverage. Missing intervals use open diamonds. Bounds are never inferred. A zero reference is shown by default.
* dumbbell consumes compare_refresh or time, carry_auc and refresh_auc. Use names, limits and xlabel to change the comparison. A missing endpoint has no connector.
* burden_recall consumes replay summaries with policy, mode, burden and recall. Use separate panels for fixed and retrospective rules. Repeated or identical attainable points can coincide. Markers are never jittered.
* lead_time takes mutually exclusive lead and count rows, unit and targets including missed events. Bars are exact bins divided by targets. The line counts leads at or above each specified value over the same denominator. Provide the full list of lead levels including known zeros when appropriate.
* heatmap takes partition, budget, value and optional budgets ordering. Values are proportions in [0,1]. Absent cells are NA. observation stacks time, status, count with an optional categories order. Include all cells, using explicit zeros only where known.
* curve requires outcome and score on a caller-filtered two-class cohort, kind="roc", "pr" or "calibration", and domain naming the evaluation population. Reliability requires probabilities on the correct horizon, and uses sklearn uniform bins (default 5). Its boundary conventions need not equal legacy fixed-bin summaries. Never reconstruct a curve from a scalar metric.
* export(figure, path, dpi=320) writes SVG text, PDF with TrueType embedding, PNG or LZW TIFF by extension. Use dpi=600 for high-resolution TIFF. Layout remains editable. Select a size appropriate for the labels and recheck after font substitution.

See examples/gallery.py for data-to-figure calls. Bootstrap draws occur explicitly in that example. No drawing function estimates uncertainty, reads clinical files or contacts databases.
