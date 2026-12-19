# Clinical time-series methods

**ClinicalDynamicRisk 0.1.0rc1** · Python 3.12 · [GitHub pre-release](https://github.com/secdelic/clinical-time-series-methods/releases/tag/v0.1.0-rc.1) · [API guide](ClinicalDynamicRisk/API.md) · [Changes](CHANGELOG.md)

Does a new risk score rank patients better at the same decision time? Does the change lead to more events detected early at a comparable alarm burden? ClinicalDynamicRisk evaluates these questions separately using fixed predictions, a schedule of decision opportunities and an event timeline.

This first release contains one independently installable research module. All examples and gallery panels use **synthetic data**. It includes no clinical database, patient records, trained model or validated bedside policy.

## Install

Use a fresh Python 3.12 environment. For the core package, install the wheel directly from the pre-release.

```sh
python -m pip install "https://github.com/secdelic/clinical-time-series-methods/releases/download/v0.1.0-rc.1/clinical_dynamic_risk-0.1.0rc1-py3-none-any.whl"
python -m pip check
```

To install the same version from Git with plotting support, use the module subdirectory. Git must be on your path.

```sh
python -m pip install "clinical-dynamic-risk[plotting] @ git+https://github.com/secdelic/clinical-time-series-methods.git@v0.1.0-rc.1#subdirectory=ClinicalDynamicRisk"
```

The [source distribution](https://github.com/secdelic/clinical-time-series-methods/releases/download/v0.1.0-rc.1/clinical_dynamic_risk-0.1.0rc1.tar.gz) also includes the examples and tests. Check downloaded files against [SHA256SUMS.txt](https://github.com/secdelic/clinical-time-series-methods/releases/download/v0.1.0-rc.1/SHA256SUMS.txt). The `Private :: Do Not Upload` classifier guards against an accidental PyPI upload. The GitHub repository is public.

## Compare two rankings

This example requires no plotting packages. Both synthetic patients have a baseline risk of 0.5. Their updated scores break the tie.

```python
from clinical_dynamic_risk.evaluation import prepare, compare_refresh

rows = []
for i, (score, outcome) in enumerate([(0.8, 1), (0.2, 0)]):
    ids = dict(patient=f"p{i}", stay=f"s{i}", episode=f"e{i}", fold=f"f{i}")
    rows.append(dict(**ids, key=f"k{i}", time=1, visible=1, score=score,
                     eligible=True, issued=True, observed=True, evaluable=True,
                     outcome=outcome, reference=dict(**ids, time=0, visible=0, score=0.5)))
result = compare_refresh(prepare(rows))
print(result["weighted_delta_auc"])  # 0.5 on these two synthetic records
```

### Define the comparison

- **Refresh vs carry.** Compare the current score with the initial score on the same jointly evaluable opportunities. Use the current outcome for both. Combine within-time differences in AUROC and average precision using positive–negative pair counts. No cross-time pairs enter this summary.
- **Cluster bootstrap.** Resample patients, stays or connected site groups with shared draws for both policies. Stay sampling can split a patient's history. Inspect invalid draws. Intervals condition on supplied scores and exclude uncertainty from refitting and model selection.
- **Alarm replay.** Supply unique event keys, episode IDs, event times and matchable flags. Specify window endpoints, horizon, silence and minimum lead in one episode-relative time unit. Lead equals event time minus alarm time. Zero lead represents simultaneous detection. Unknown outcomes can consume alarm capacity without earning credit. Recall counts distinct detected events over all matchable targets.
- **Policy choice.** Compare one initial decision, carrying the initial score forward and refreshing at each decision. Define a common baseline population when needed. Use prespecified cutoffs for prospective-style replay. A budget computed from the full score distribution is retrospective.

See the [input contract and worked replay](ClinicalDynamicRisk/API.md) for availability checks, ties and denominators. Eligibility, outcomes, calibration, held-out provenance and clinical interpretation remain the caller's responsibility.

## Reproduce the synthetic gallery

With plotting installed, run these commands from the root of the [tagged source tree](https://github.com/secdelic/clinical-time-series-methods/tree/v0.1.0-rc.1). Each figure shows paired rankings, uncertainty, alarm burden, lead time, group recall and observation status. These small samples illustrate software behavior only.

```sh
python -I -B ClinicalDynamicRisk/examples/hypotension.py
python -I -B ClinicalDynamicRisk/examples/kidney.py
python -I -B ClinicalDynamicRisk/examples/gallery.py output
```

### Recurrent hypotension · Synthetic data

Minute-scale decisions with overlapping six-minute windows, a recording gap and a four-minute silence period. [Example](ClinicalDynamicRisk/examples/hypotension.py) · [SVG](gallery/hypotension.svg) · [PDF](gallery/hypotension.pdf)

![Synthetic data showing recurrent hypotension rankings and event replay](gallery/hypotension.png)

### Renal deterioration · Synthetic data

Intermittent assays with a 24-hour horizon, missing observations and withdrawal at the first qualifying rise. [Example](ClinicalDynamicRisk/examples/kidney.py) · [SVG](gallery/kidney.svg) · [PDF](gallery/kidney.pdf)

![Synthetic data showing renal deterioration rankings and event replay](gallery/kidney.png)

[Installation and tests](ClinicalDynamicRisk/README.md) · [Figure generation](ClinicalDynamicRisk/examples/gallery.py) · [API and plotting options](ClinicalDynamicRisk/API.md)

## Scope and attribution

This pre-release provides general evaluation methods extracted after research analyses. It does not reproduce an entire study, train clinical models or establish clinical validity. AI assistance contributed to code development, testing, documentation and release preparation.

The maintenance account is [secdelic](https://github.com/secdelic). Academic authorship and rights-holder attribution remain unconfirmed. Public access grants no new license for project materials. See the [rights notice](ClinicalDynamicRisk/LICENSE) and [method and dependency attributions](ClinicalDynamicRisk/NOTICE). Third-party terms remain in effect.

**Provisional software citation**

ClinicalDynamicRisk. Version 0.1.0rc1 [computer software, pre-release]. Clinical time-series methods. 2026-12-19. https://github.com/secdelic/clinical-time-series-methods/releases/tag/v0.1.0-rc.1
