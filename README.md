# Fuzzy Logic for Long–Short Equities

Bachelor’s thesis code for turning RSI, the MACD histogram, and the stochastic oscillator into long, short, or flat positions. The runnable path uses a seeded genetic search to tune a fuzzy rule system, then compares it with the untuned rule system and buy-and-hold on a separate period.

**The original thesis and notebooks are archival.** This is a corrected research implementation, not a reproduction of their reported numbers. The historical input CSVs were not in the public repository. The bundled sample is synthetic.

## Quick start

Python 3.10 or newer; the pinned environment was verified on Python 3.12.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py --sample
```

The sample run needs no API key, market-data download, or notebook. It writes a JSON summary and three holdout ledgers to `results/synthetic_weekly/`.

## Run historical data

```sh
python main.py --data time_series/Apple_weekly.csv time_series/Chevron_weekly.csv --out results
```

Each CSV needs `Date,Open,High,Low,Close`. Dates must be unique and use `YYYY-MM-DD`; the loader sorts rows before calculating indicators. Use consistent split/dividend adjustments across all four OHLC columns. Use weekly bars by default; if introducing another regular frequency, set `--periods-per-year` accordingly. In a research report, document the input source, frequency, universe selection, adjustment convention, and licensing separately. CSVs are not downloaded by the tool. Results are **per ticker**, not the NAV of a multi-asset portfolio.

Useful arguments: `--train-fraction`, `--seed`, `--generations`, `--population`, `--folds`, `--fee-bps`, `--slippage-bps`, `--borrow-annual` and `--risk-free-annual`. Run `python main.py --help` for the full list. Rates are decimals; execution charges are in basis points per dollar traded.

## What the backtest does

1. **Build causal features.** RSI uses Wilder smoothing, MACD is the histogram, and stochastic uses smoothed %K. Warm-up is dropped. Test features may use prior price history but never later bars. MACD scaling uses training-only float bounds; test values outside those bounds are clipped and counted. A constant training MACD maps to the midpoint.
2. **Tune on training data only.** The optimizer scores forward folds within training, fitting each fold's scaler only on its preceding history. The score is mean annualized Sharpe of **net strategy returns**, not stock returns. The seed and fitness trace are saved. It then fits the scaler on the full training slice and freezes the learned parameters before the holdout. The two fuzzy variants use identical rules. The original contradictory overbought premise maps to Sell only; the current transparent min/max centroid implementation replaces the old inference path and may differ numerically.
3. **Trade at the next open.** A close signal can only change the next bar’s opening position. The previous position receives the overnight move. The ledger marks equity to each close, including the final open trade, and charges fees and slippage on actual traded notional. It accrues borrow on prior-close short notional across the calendar interval to the next open. It does not model intraday borrow, exit at the end of the test, earn interest on cash, or implement a brokerage margin policy. A nonpositive marked NAV stops trading.
4. **Use the same test period for all comparators.** Each arm starts flat with equity 1 immediately before the first test open. Tuned and untuned fuzzy models may act on the final training bar’s completed signal at that open. Buy-and-hold starts long at the first test open and stays long. The last close signal is recorded but never executed without a later bar. Holdout metrics and ledgers are exported separately from the training-validation search trace.

`summary.json` records the input file hash, train/test dates, search settings, cost assumptions, final genes, and held-out return, Sharpe, drawdown, and turnover. A zero-variance Sharpe is undefined in reported results and appears as `null`. The report deliberately does not aggregate performance across tickers or claim outperformance.

## Repository map

- `src/technical_analysis.py` and `src/fuzzy_logic.py`: indicators and rule inference
- `src/optimization.py` and `src/evaluation.py`: training folds and execution ledger
- `tests/` and `fixtures/`: regression cases and offline data
- `notebooks/` and `thesis/`: unmodified original research artifacts
