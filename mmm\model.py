from itertools import product

import numpy as np

from .core import geometric_adstock


def adstock_matrix(df, channels, decays):
    """Return adstocked channel columns scaled to a common 0-1 range."""
    cols = []
    for channel, decay in zip(channels, decays):
        spend = df[channel].to_numpy(dtype=float)
        if spend.max() > 0:
            spend = spend / 100.0
        cols.append(geometric_adstock(spend, decay))
    return np.column_stack(cols)


def _ridge_fit(X, y, ridge=1e-3):
    """Ridge regression without penalizing the intercept."""
    penalties = np.eye(X.shape[1]) * ridge
    penalties[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + penalties, X.T @ y)


def fit_mmm(df, channels, decay_grid=(0.0, 0.2, 0.4, 0.6, 0.8), ridge=1e-3):
    """Fit an adstocked linear marketing mix model by grid search over decays."""
    y = df['sales'].to_numpy(dtype=float)
    t = np.arange(len(y), dtype=float)
    seasonal = np.sin(2 * np.pi * t / 52.0)
    best = None
    for decays in product(decay_grid, repeat=len(channels)):
        X_channels = adstock_matrix(df, channels, decays)
        X = np.column_stack([np.ones(len(y)), t, seasonal, X_channels])
        beta = _ridge_fit(X, y, ridge=ridge)
        pred = X @ beta
        sse = float(np.sum((y - pred) ** 2))
        if best is None or sse < best['sse']:
            best = {
                'decays': dict(zip(channels, decays)),
                'coefficients': dict(zip(channels, beta[3:])),
                'intercept': float(beta[0]),
                'trend': float(beta[1]),
                'seasonal': float(beta[2]),
                'sse': sse,
                'r2': float(1.0 - sse / np.sum((y - y.mean()) ** 2)),
                'predictions': pred,
                'X_channels': X_channels,
            }
    if best is None:
        raise ValueError('no decay combinations were evaluated')
    return best


def channel_contributions(df, model):
    """Return an attributed contribution column for each modeled channel."""
    channels = list(model['coefficients'].keys())
    contrib = model['X_channels'] * np.array([model['coefficients'][c] for c in channels])
    out = {channel: contrib[:, i] for i, channel in enumerate(channels)}
    out['total'] = contrib.sum(axis=1)
    return out
