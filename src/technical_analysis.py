"""Causal indicators computed at each completed bar's close."""
import numpy as np
import pandas as pd

FEATURES = ["RSI", "MACD", "STO"]


def technical_append(prices: pd.DataFrame) -> pd.DataFrame:
    out = prices.copy()
    close = out["Close"]
    change = close.diff()
    ups, downs = change.clip(lower=0), (-change).clip(lower=0)
    # Wilder RSI seeds with the first 14 changes, then uses recursive smoothing.
    def wilder(values):
        if len(values) <= 14:
            return pd.Series(np.nan, index=values.index, dtype=float)
        seed_and_tail = pd.concat([pd.Series([values.iloc[1:15].mean()], index=[values.index[14]]),
                                   values.iloc[15:]])
        return seed_and_tail.ewm(alpha=1 / 14, adjust=False).mean().reindex(values.index)

    up, down = wilder(ups), wilder(downs)
    rsi = 100 - 100 / (1 + up / down.where(down > 0))
    out["RSI"] = rsi.mask(down.eq(0) & up.gt(0), 100).mask(down.eq(0) & up.eq(0), 50)
    line = (close.ewm(span=12, min_periods=12, adjust=False).mean()
            - close.ewm(span=26, min_periods=26, adjust=False).mean())
    out["MACD"] = line - line.ewm(span=9, min_periods=9, adjust=False).mean()
    low, high = out["Low"].rolling(14).min(), out["High"].rolling(14).max()
    width = high - low
    raw_sto = (100 * (close - low) / width.where(width > 0)).mask(width.eq(0), 50)
    out["STO"] = raw_sto.rolling(3).mean()  # Slow %K; original notebook used smoothed %K.
    return out.dropna(subset=FEATURES).reset_index(drop=True)
