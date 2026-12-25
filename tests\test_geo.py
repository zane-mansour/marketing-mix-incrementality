import unittest

from mmm.geo import bootstrap_did, difference_in_differences, simulate_geo_experiment


class TestGeo(unittest.TestCase):
    def test_did_recovers_positive_lift(self):
        df = simulate_geo_experiment(seed=42, true_lift=0.08)
        estimate = difference_in_differences(df)
        self.assertGreater(estimate, 0)

    def test_bootstrap_interval_is_ordered(self):
        df = simulate_geo_experiment(seed=42, true_lift=0.08)
        lower, upper = bootstrap_did(df, n_bootstrap=50, seed=1)
        self.assertLess(lower, upper)


if __name__ == '__main__':
    unittest.main()
