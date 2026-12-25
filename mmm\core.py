import numpy as np
import pandas as pd


def geometric_adstock(x, decay):
    """Geometric adstock: out[t] = x[t] + decay * out[t-1]."""
    if not 0.0 <= decay < 1.0:
        raise ValueError('decay must be in [0, 1)')
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError('x must be a non-empty 1-D array')
    out = np.empty_like(x)
    out[0] = x[0]
    for t in range(1, x.size):
        out[t] = x[t] + decay * out[t - 1]
    return out


def simulate_mmm_data(n_weeks=104, seed=42):
    """Create weekly marketing spend and sales with known adstock effects."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_weeks, dtype=float)
    seasonal = 1.0 + 0.15 * np.sin(2 * np.pi * t / 52.0)
    tv_spend = np.maximum(0.0, 60.0 * seasonal + rng.normal(0, 4.0, n_weeks))
    search_spend = np.maximum(0.0, 35.0 * seasonal + rng.normal(0, 3.0, n_weeks))
    social_spend = np.maximum(0.0, 20.0 * seasonal + rng.normal(0, 2.0, n_weeks))

    true_decays = {'tv': 0.5, 'search': 0.3, 'social': 0.1}
    tv_ad = geometric_adstock(tv_spend / 100.0, true_decays['tv'])
    search_ad = geometric_adstock(search_spend / 100.0, true_decays['search'])
    social_ad = geometric_adstock(social_spend / 100.0, true_decays['social'])
    noise = rng.normal(0, 6.0, n_weeks)
    sales = (
        300.0
        + 0.5 * t
        + 20.0 * np.sin(2 * np.pi * t / 52.0)
        + 180.0 * tv_ad
        + 120.0 * search_ad
        + 80.0 * social_ad
        + noise
    )
    return pd.DataFrame({
        'week': np.arange(1, n_weeks + 1),
        'tv_spend': tv_spend,
        'search_spend': search_spend,
        'social_spend': social_spend,
        'sales': sales,
    })
