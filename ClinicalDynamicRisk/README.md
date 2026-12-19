# ClinicalDynamicRisk 0.1.0rc1

Evaluate paired risk rankings, resample clusters and replay event-level alarms using supplied predictions. This research package contains no patient data, trained model or clinical decision rule.

## Run from the extracted source

In a fresh Python 3.12 environment, change to the directory containing this file and pyproject.toml.

~~~sh
python -m pip install .
python -m pip check
python -I -B examples/minimal.py
python -I -B tests/test_evaluation.py
python -m pip install ".[plotting]"
python -I -B tests/test_plotting.py
python -I -B examples/hypotension.py
python -I -B examples/kidney.py
python -I -B examples/gallery.py output
~~~

All examples use synthetic data. The gallery uses a headless canvas and saves PNG, SVG and PDF files. See the [API guide](API.md) for field definitions, matching rules, missing outcomes and interval limitations. The [versioned repository](https://github.com/secdelic/clinical-time-series-methods/tree/v0.1.0-rc.1) includes the gallery and installation alternatives.

## Distribution

This public GitHub pre-release grants no new license. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The classifier `Private :: Do Not Upload` guards against uploading to PyPI. AI assistance contributed to implementation, testing and documentation.
