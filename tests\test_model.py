import unittest

from mmm.core import simulate_mmm_data
from mmm.model import channel_contributions, fit_mmm


class TestModel(unittest.TestCase):
    def test_mmm_fits_synthetic_data(self):
        df = simulate_mmm_data(n_weeks=104, seed=42)
        model = fit_mmm(df, ['tv_spend', 'search_spend', 'social_spend'])
        self.assertGreater(model['r2'], 0.9)
        self.assertIn('tv_spend', model['decays'])
        contrib = channel_contributions(df, model)
        self.assertEqual(len(contrib['total']), len(df))
        self.assertGreater(contrib['total'].mean(), 0)


if __name__ == '__main__':
    unittest.main()
