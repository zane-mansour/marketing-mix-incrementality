# Marketing Mix & Incrementality

A lightweight marketing analytics project covering media-mix modeling and geo-experiment measurement.

## What is included

- **Geometric adstock** — carries media effects forward across weeks.
- **Media-mix model** — fits channel contributions with a grid search over adstock decays and ridge regression, with trend and seasonal controls.
- **Geo-experiment analysis** — region-level pre/post difference-in-differences with a region bootstrap confidence interval.
- **Synthetic data generator** — weekly spend and sales data with known structure, for reproducible demos and tests.
- **Unit tests** — standard-library `unittest` coverage for adstock, MMM fit, and geo measurement.

## Demo results

Running `python demo.py` on the synthetic 104-week data produced:

- **MMM fit:** R² = **0.984**.
- Estimated adstock decays: TV 0.4, search 0.2, social 0.6.
- Average weekly contributions: TV **213.8**, search **45.2**, social **43.6**.
- Synthetic geo experiment: estimated lift **8.71** with a 95% bootstrap interval of **8.01 to 9.47**.

These are synthetic-data results used to exercise the methods, not claims about a production campaign.

## Run it

```bash
pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

## Files

- `mmm/core.py` — adstock and synthetic market simulation.
- `mmm/model.py` — MMM fitting and channel attribution.
- `mmm/geo.py` — geo-experiment difference-in-differences and bootstrap.
- `tests/` — unit tests.
- `demo.py` — reproducible example output.


---
Part of [Zane Mansour's portfolio](https://zane-mansour.github.io).
