"""Self-financing one-asset backtest, with next-open execution and close marks."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Assumptions:
    fee_bps: float = 5.0
    slippage_bps: float = 5.0
    borrow_annual: float = 0.02
    risk_free_annual: float = 0.0
    periods_per_year: int = 52

    def __post_init__(self):
        costs = (self.fee_bps, self.slippage_bps, self.borrow_annual)
        if not all(np.isfinite(v) and v >= 0 for v in costs):
            raise ValueError("Trading and borrow costs must be finite and nonnegative")
        if self.fee_bps + self.slippage_bps >= 10_000:
            raise ValueError("Combined transaction costs must be under 100%")
        if not np.isfinite(self.risk_free_annual) or self.risk_free_annual <= -1:
            raise ValueError("Annual risk-free rate must be finite and greater than -100%")
        if self.periods_per_year <= 0:
            raise ValueError("Periods per year must be positive")


def backtest(bars: pd.DataFrame, signals, spec: Assumptions, initial_signal=0) -> pd.DataFrame:
    s = np.asarray(signals, dtype=float)
    if s.shape != (len(bars),) or not np.isin(s, [-1, 0, 1]).all() or initial_signal not in (-1, 0, 1):
        raise ValueError("Expected one signal in {-1, 0, +1} per bar")
    if bars.empty or not bars.Date.is_monotonic_increasing or not bars.Date.is_unique:
        raise ValueError("Backtest requires unique oldest-first bars")
    opens, closes = bars.Open.to_numpy(float), bars.Close.to_numpy(float)
    if not np.isfinite(opens).all() or not np.isfinite(closes).all() or min(opens.min(), closes.min()) <= 0:
        raise ValueError("Backtest requires finite positive prices")
    day = bars.Date.to_numpy(dtype="datetime64[D]").astype("int64")
    if bars.Date.isna().any() or (np.diff(day) <= 0).any():
        raise ValueError("Backtest dates must be distinct valid calendar days")
    targets = np.r_[initial_signal, s[:-1]]
    nav, shares = 1.0, 0.0
    cost = (spec.fee_bps + spec.slippage_bps) / 10_000
    rows = []
    insolvent = False
    for i, (op, cl, target) in enumerate(zip(opens, closes, targets)):
        prior_nav = nav
        borrow = (max(-shares * closes[i - 1], 0) * spec.borrow_annual * (day[i] - day[i - 1]) / 365
                  if i else 0.0)
        at_open = nav + (shares * (op - closes[i - 1]) if i else 0) - borrow
        traded, friction, exposure = 0.0, 0.0, 0.0
        if at_open > 0 and not insolvent:
            old_notional = shares * op
            # Exact post-cost NAV at the open: E' = E - k * |target*E' - old_notional|.
            side = np.sign(target * at_open - old_notional)
            after_cost = (at_open + cost * side * old_notional) / (1 + cost * side * target)
            if after_cost > 0:
                shares = target * after_cost / op
                traded = abs(shares * op - old_notional)
                friction = cost * traded
                nav = after_cost + shares * (cl - op)
                exposure = target
            else:
                nav = 0.0
                friction, traded = at_open, at_open / cost
        else:
            nav = 0.0
        if not np.isfinite(nav):
            raise ValueError("Non-finite equity; check the input prices and adjustment convention")
        if nav <= 0:
            nav, shares, insolvent = 0.0, 0.0, True
        rows.append((bars.Date.iloc[i], float(s[i]), float(target), float(exposure), nav,
                     nav / prior_nav - 1 if prior_nav else 0.0,
                     traded / prior_nav if prior_nav else 0.0, friction, borrow, insolvent))
    return pd.DataFrame(rows, columns=["Date", "close_signal", "open_target", "executed_weight", "equity",
                                        "return", "turnover", "trade_cost", "borrow_cost", "insolvent"])


def metrics(ledger: pd.DataFrame, spec: Assumptions) -> dict:
    rets = ledger["return"].to_numpy(float)
    rate = np.expm1(np.log1p(spec.risk_free_annual) / spec.periods_per_year)
    excess = rets - rate
    std = excess.std(ddof=1) if len(rets) > 1 else 0
    equity = ledger["equity"].to_numpy(float)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    return {
        "bars": int(len(ledger)),
        "total_return": float(equity[-1] - 1),
        "annualized_sharpe": float(np.sqrt(spec.periods_per_year) * excess.mean() / std) if std > 1e-12 else None,
        "max_drawdown": float(1 - np.min(equity / peaks)),
        "turnover": float(ledger["turnover"].sum()),
        "trade_cost_in_initial_nav_units": float(ledger["trade_cost"].sum()),
        "borrow_cost_in_initial_nav_units": float(ledger["borrow_cost"].sum()),
        "insolvent": bool(ledger["insolvent"].any()),
    }
