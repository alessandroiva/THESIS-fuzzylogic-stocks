"""Seeded genetic search scored only on forward folds inside the training period."""
import numpy as np
import pandas as pd
from src.evaluation import Assumptions, backtest, metrics
from src.fuzzy_logic import DEFAULT, Scaler, bound_gene, signal


def forward_folds(train: pd.DataFrame, count: int):
    if not 2 <= count <= 10:
        raise ValueError("Choose between two and ten training folds")
    first = len(train) // 2
    edges = np.linspace(first, len(train), count + 1, dtype=int)
    if np.diff(edges).min() < 3:
        raise ValueError("Choose 2–10 training folds, with at least three bars in each")
    for lo, hi in zip(edges[:-1], edges[1:]):
        scaler = Scaler.fit(train.iloc[:lo])
        sample = train.iloc[lo - 1:hi].reset_index(drop=True)
        yield sample.iloc[1:].reset_index(drop=True), scaler.transform(sample)


def optimize(train, spec: Assumptions, seed: int, generations: int, population: int, fold_count: int):
    if generations < 1 or population < 4:
        raise ValueError("Require at least one generation and a population of at least four")
    if seed < 0:
        raise ValueError("Seed must be nonnegative")
    folds = list(forward_folds(train, fold_count))
    rng = np.random.default_rng(seed)

    def objective(g):
        scores = []
        for bars, features in folds:
            s = signal(features, g)
            m = metrics(backtest(bars, s[1:], spec, initial_signal=s[0]), spec)
            if m["insolvent"]:
                # Later candidate sizes cannot compensate for portfolio ruin.
                return -1e9
            # Sharpe is computed on net strategy returns. A zero-variance
            # fold contributes zero, rather than an infinite score.
            scores.append(m["annualized_sharpe"] or 0.0)
        return float(np.mean(scores))

    pool = [DEFAULT.copy(), *(bound_gene(DEFAULT + rng.normal(0, .12, 19)) for _ in range(population - 1))]
    best, best_value = DEFAULT.copy(), -np.inf
    history = []
    for generation in range(generations):
        ranked = sorted(((objective(g), i, g) for i, g in enumerate(pool)),
                        key=lambda row: (-row[0], row[1]))
        value, _, champion = ranked[0]
        if value > best_value:
            best, best_value = champion.copy(), value
        history.append({"generation": generation + 1, "best_mean_validation_sharpe": best_value})
        elite = [g for _, _, g in ranked[:max(2, population // 4)]]
        pool = [g.copy() for g in elite]
        while len(pool) < population:
            a, b = rng.integers(0, len(elite), size=2)
            child = np.where(rng.random(19) < .5, elite[a], elite[b]).copy()
            mask = rng.random(19) < .28
            child[mask] += rng.normal(0, .08, mask.sum())
            pool.append(bound_gene(child))
    return best, history
