import unittest
import numpy as np
import pandas as pd
from src.evaluation import Assumptions, backtest, metrics

NO_COST = Assumptions(fee_bps=0, slippage_bps=0, borrow_annual=0)


def bars(opens, closes):
    return pd.DataFrame({"Date": pd.date_range("2022-01-07", periods=len(opens), freq="7D"),
                         "Open": opens, "Close": closes})


class AccountingTests(unittest.TestCase):
    def test_open_terminal_position_is_marked(self):
        x = backtest(bars([100, 100, 120], [100, 120, 130]), [1, 1, 1], NO_COST)
        np.testing.assert_allclose(x.equity, [1, 1.2, 1.3])

    def test_next_open_and_overnight_position_belong_to_previous_signal(self):
        x = backtest(bars([100, 110, 150], [100, 120, 150]), [1, -1, 0], NO_COST)
        np.testing.assert_array_equal(x.open_target.to_numpy(), [0, 1, -1])
        np.testing.assert_allclose(x.equity, [1, 120/110, 150/110])

    def test_current_close_signal_cannot_change_current_return(self):
        b = bars([100, 109, 108], [103, 106, 112])
        first = backtest(b, [1, 1, -1], NO_COST)
        second = backtest(b, [1, -1, -1], NO_COST)
        np.testing.assert_allclose(first.equity[:2], second.equity[:2])
        self.assertNotAlmostEqual(first.equity.iloc[-1], second.equity.iloc[-1])

    def test_turnover_cost_is_charged_on_actual_notional(self):
        c = Assumptions(fee_bps=100, slippage_bps=0, borrow_annual=0)
        x = backtest(bars([100, 100, 100], [100, 100, 100]), [-1, -1, 0], c, initial_signal=1)
        np.testing.assert_allclose(x.equity, [1/1.01, .99/1.01**2, .99/1.01**2])
        self.assertAlmostEqual(x.trade_cost.iloc[1], .01 * (x.equity.iloc[0] + x.equity.iloc[1]))

    def test_borrow_charge(self):
        b = bars([100, 100], [100, 100])
        c = Assumptions(fee_bps=0, slippage_bps=0, borrow_annual=.365)
        x = backtest(b, [-1, -1], c, initial_signal=-1)
        np.testing.assert_allclose(x.equity, [1, .993])

    def test_buy_and_hold_matches_the_initial_open_to_terminal_close(self):
        x = backtest(bars([100, 113, 119], [110, 120, 133]), [1, 1, 1], NO_COST, initial_signal=1)
        self.assertAlmostEqual(x.equity.iloc[-1], 1.33)
        np.testing.assert_allclose(x.turnover.iloc[1:], 0, atol=1e-12)

    def test_short_loss_stops_at_ruin(self):
        x = backtest(bars([100, 100, 100], [100, 300, 50]), [-1, 1, 1], NO_COST, initial_signal=-1)
        np.testing.assert_allclose(x.equity, [1, 0, 0])
        np.testing.assert_allclose(x["return"], [0, -1, 0])
        self.assertTrue(metrics(x, NO_COST)["insolvent"])

    def test_sharpe_measures_strategy_and_annual_rate_conversion(self):
        b = bars([100, 100, 100], [120, 82, 126])
        spec = Assumptions(fee_bps=0, slippage_bps=0, borrow_annual=0, risk_free_annual=.03)
        a = backtest(b, [1, 1, 1], spec, initial_signal=1)
        z = backtest(b, [-1, -1, -1], spec, initial_signal=-1)
        period_rate = (1.03 ** (1 / 52)) - 1
        self.assertAlmostEqual(metrics(a, spec)["annualized_sharpe"],
                               np.sqrt(52) * (a["return"].mean() - period_rate) / a["return"].std())
        self.assertNotAlmostEqual(metrics(a, spec)["annualized_sharpe"], metrics(z, spec)["annualized_sharpe"])
