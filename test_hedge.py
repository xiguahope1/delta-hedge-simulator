import unittest

import numpy as np

from hedge import gbm, hedge, option


class HedgeTests(unittest.TestCase):
    def test_one_step_cash_account_with_stock_entry_and_liquidation(self):
        for kind, payoff in [("call", 10), ("put", 0)]:
            with self.subTest(kind=kind):
                premium, delta, _ = option(100, 100, 0.5, 0.04, 0.2, kind)
                cash = (premium - delta * 100 - abs(delta) * 100 * 0.001) * np.exp(0.02)
                expected = cash + delta * 110 - abs(delta) * 110 * 0.001 - payoff
                result = hedge([100, 110], [0, 0.5], 100, 0.2, 0.04, kind, cost_bps=10)
                np.testing.assert_allclose(result.pnl, expected)

    def test_attribution_and_cost_on_irregular_grid(self):
        times = np.array([0, 0.02, 0.03, 0.13, 0.25])
        prices = gbm(100, times, 0.2, 0.04, 50, 42)
        base = hedge(prices, times, 100, 0.25, 0.04)
        coarse = hedge(prices, times, 100, 0.25, 0.04, every=3, cost_bps=7)
        np.testing.assert_array_equal(base.stale_delta_pnl, 0)
        np.testing.assert_allclose(coarse.base_grid_error, base.pnl, atol=1e-10)
        np.testing.assert_allclose(
            coarse.pnl, base.pnl + coarse.stale_delta_pnl - coarse.friction, atol=1e-10
        )
        self.assertTrue(np.all(coarse.friction > 0))

    def test_matched_vol_error_declines_with_more_frequent_rebalancing(self):
        times = np.linspace(0, 0.25, 253)
        prices = gbm(100, times, 0.2, 0.04, 3000, 42)
        fine = hedge(prices, times, 100, 0.2, 0.04)
        coarse = hedge(prices, times, 100, 0.2, 0.04, every=21)
        rms = lambda pnl: np.sqrt(np.mean(pnl**2))
        self.assertLess(rms(fine.pnl), rms(coarse.pnl))


if __name__ == "__main__":
    unittest.main()
