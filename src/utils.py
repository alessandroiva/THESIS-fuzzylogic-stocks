"""Validated, oldest-first OHLC input."""
from pathlib import Path
import numpy as np
import pandas as pd

COLUMNS = ["Date", "Open", "High", "Low", "Close"]


def validate_prices(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(COLUMNS) - set(frame)
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
    out = frame.loc[:, COLUMNS].copy()
    # A bar date labels a session, not an intraday timestamp. Require unambiguous ISO dates.
    date_text = out["Date"].astype(str)
    if not date_text.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Date must use YYYY-MM-DD")
    out["Date"] = pd.to_datetime(date_text, format="%Y-%m-%d", errors="raise")
    if out.empty or out["Date"].duplicated().any():
        raise ValueError("Expected non-empty data with one row per date")
    out[COLUMNS[1:]] = out[COLUMNS[1:]].apply(pd.to_numeric, errors="raise").astype(float)
    a = out[COLUMNS[1:]].to_numpy()
    if not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError("OHLC must contain finite positive prices")
    if (out["Low"] > out[["Open", "Close"]].min(axis=1)).any() or (
        out["High"] < out[["Open", "Close"]].max(axis=1)
    ).any():
        raise ValueError("Each Open and Close must be inside [Low, High]")
    return out.sort_values("Date").reset_index(drop=True)


def read_prices(path: Path) -> pd.DataFrame:
    return validate_prices(pd.read_csv(path, dtype={"Date": "string"}))


def chronological_split(frame: pd.DataFrame, train_fraction: float):
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not frame["Date"].is_monotonic_increasing or not frame["Date"].is_unique:
        raise ValueError("Split requires unique oldest-first dates")
    cut = int(len(frame) * train_fraction)
    if cut < 20 or len(frame) - cut < 5:
        raise ValueError("After indicator warm-up, require at least 20 train and 5 test bars")
    return frame.iloc[:cut].reset_index(drop=True), frame.iloc[cut:].reset_index(drop=True)
