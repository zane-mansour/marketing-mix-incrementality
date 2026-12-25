import unittest

from mmm.core import geometric_adstock, simulate_mmm_data


class TestCore(unittest.TestCase):
    def test_adstock_recurrence(self):
        result = geometric_adstock([1.0, 1.0, 1.0], 0.5)
        expected = [1.0, 1.5, 1.75]
        for got, want in zip(result, expected):
            self.assertAlmostEqual(got, want, places=6)

    def test_simulated_data_shape_and_columns(self):
        df = simulate_mmm_data(n_weeks=52, seed=1)
        self.assertEqual(len(df), 52)
        self.assertTrue({'tv_spend', 'search_spend', 'social_spend', 'sales'}.issubset(df.columns))


if __name__ == '__main__':
    unittest.main()
