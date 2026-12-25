from mmm.core import simulate_mmm_data
from mmm.geo import bootstrap_did, difference_in_differences, simulate_geo_experiment
from mmm.model import channel_contributions, fit_mmm


if __name__ == '__main__':
    df = simulate_mmm_data(n_weeks=104, seed=42)
    model = fit_mmm(df, ['tv_spend', 'search_spend', 'social_spend'])
    contrib = channel_contributions(df, model)
    print('MMM fit: R2 = %.3f' % model['r2'])
    print('Estimated decays:', {k: round(v, 2) for k, v in model['decays'].items()})
    print('Average weekly channel contribution:')
    for channel in ['tv_spend', 'search_spend', 'social_spend']:
        print('  %-24s %.1f' % (channel, contrib[channel].mean()))

    geo = simulate_geo_experiment(seed=42, true_lift=0.08)
    estimate = difference_in_differences(geo)
    lower, upper = bootstrap_did(geo, n_bootstrap=200, seed=1)
    print('Geo experiment synthetic lift estimate: %.2f (95%% CI %.2f to %.2f)' % (estimate, lower, upper))
