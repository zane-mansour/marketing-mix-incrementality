import numpy as np
import pandas as pd


def simulate_geo_experiment(n_regions=40, n_pre=8, n_post=8, true_lift=0.08, seed=42):
    """Generate a region-level pre/post geo experiment."""
    rng = np.random.default_rng(seed)
    treatment = np.zeros(n_regions, dtype=int)
    treatment[: n_regions // 2] = 1
    baseline = rng.normal(100.0, 12.0, n_regions)
    rows = []
    for region in range(n_regions):
        region_effect = rng.normal(0.0, 2.0)
        for period in range(n_pre + n_post):
            post = int(period >= n_pre)
            trend = 0.003 * period
            noise = rng.normal(0.0, 2.0)
            sales = baseline[region] * (1.0 + trend) + region_effect
            if treatment[region] and post:
                sales *= (1.0 + true_lift)
            rows.append((region, int(treatment[region]), post, sales + noise))
    return pd.DataFrame(rows, columns=['region', 'treated', 'post', 'sales'])


def _did_point(df, treated, post):
    means = df.groupby(['treated', 'post'])['sales'].mean()
    return (means[(1, 1)] - means[(1, 0)]) - (means[(0, 1)] - means[(0, 0)])


def difference_in_differences(df):
    """Difference-in-differences estimate of the post-period treatment lift."""
    return float(_did_point(df, df['treated'], df['post']))


def bootstrap_did(df, n_bootstrap=500, seed=42):
    """Region-level bootstrap confidence interval for the DiD estimate."""
    rng = np.random.default_rng(seed)
    regions = df['region'].unique()
    estimates = []
    for _ in range(n_bootstrap):
        sample_regions = rng.choice(regions, size=len(regions), replace=True)
        pieces = []
        for new_id, old_id in enumerate(sample_regions):
            piece = df[df['region'] == old_id].copy()
            piece['region'] = new_id
            pieces.append(piece)
        estimates.append(_did_point(pd.concat(pieces, ignore_index=True), None, None))
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return float(lower), float(upper)
