"""Inspectable Gaussian input memberships and a fixed Mamdani rule base."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

ORDER = ("RSI", "MACD", "STO")
LOW, MID, HIGH = range(3)
# The duplicated low-MACD / high-RSI / high-STO premise is explicitly sell.
RULES = (
    (((1, HIGH), (0, LOW), (2, LOW)), 1),
    (((1, HIGH), (0, MID), (2, MID)), 1),
    (((1, LOW), (0, MID), (2, HIGH)), -1),
    (((0, HIGH), (2, LOW)), -1),
    (((1, LOW), (0, HIGH), (2, HIGH)), -1),
)
GRID = np.linspace(-1, 1, 101)
BUY = np.clip((GRID + 0.3) / 0.6, 0, 1)
SELL = BUY[::-1].copy()
DEFAULT = np.r_[np.tile([0.15, 0.5, 0.85], 3), np.full(9, 0.20), 0.0]


@dataclass(frozen=True)
class Scaler:
    macd_min: float
    macd_max: float

    @classmethod
    def fit(cls, training: pd.DataFrame):
        x = training["MACD"].to_numpy(dtype=float)
        if len(x) == 0 or not np.isfinite(x).all():
            raise ValueError("Invalid MACD calibration data")
        return cls(float(x.min()), float(x.max()))

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        a = frame[list(ORDER)].to_numpy(dtype=float, copy=True)
        if not np.isfinite(a).all():
            raise ValueError("Non-finite indicator")
        a[:, [0, 2]] /= 100
        spread = self.macd_max - self.macd_min
        a[:, 1] = (a[:, 1] - self.macd_min) / spread if spread > 1e-12 else 0.5
        return np.clip(a, 0, 1)


def bound_gene(gene) -> np.ndarray:
    g = np.asarray(gene, dtype=float).copy()
    if g.shape != (19,) or not np.isfinite(g).all():
        raise ValueError("Expected 19 finite fuzzy parameters")
    g[:9] = np.sort(np.clip(g[:9], 0, 1).reshape(3, 3), axis=1).ravel()
    g[9:18] = np.clip(g[9:18], 0.06, 0.55)
    g[18] = np.clip(g[18], -0.25, 0.25)
    return g


def fuzzy_scores(x: np.ndarray, gene) -> np.ndarray:
    g = bound_gene(gene)
    membership = np.exp(-0.5 * ((x[:, :, None] - g[:9].reshape(3, 3))
                                / g[9:18].reshape(3, 3)) ** 2)
    pos, neg = np.zeros(len(x)), np.zeros(len(x))
    for premise, action in RULES:
        strength = np.minimum.reduce([membership[:, i, j] for i, j in premise])
        dest = pos if action > 0 else neg
        np.maximum(dest, strength, out=dest)
    combined = np.maximum(np.minimum(pos[:, None], BUY), np.minimum(neg[:, None], SELL))
    mass = combined.sum(axis=1)
    return np.divide((combined * GRID).sum(axis=1), mass, out=np.zeros(len(x)), where=mass > 1e-12)


def signal(x: np.ndarray, gene) -> np.ndarray:
    g = bound_gene(gene)
    score = fuzzy_scores(x, g) - g[-1]
    return np.select([score > 1e-10, score < -1e-10], [1, -1], default=0)
