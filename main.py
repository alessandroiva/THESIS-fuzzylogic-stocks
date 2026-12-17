"""Run corrected Fuzzy Logic research pipeline on weekly OHLC data."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from src.evaluation import Assumptions, backtest, metrics
from src.fuzzy_logic import DEFAULT, Scaler, signal
from src.optimization import optimize
from src.technical_analysis import technical_append
from src.utils import chronological_split, read_prices


def run(path, out, *, train_fraction, seed, generations, population, folds, spec, sample=False):
    features = technical_append(read_prices(path))
    train, holdout = chronological_split(features, train_fraction)
    best, history = optimize(train, spec, seed, generations, population, folds)
    scaler = Scaler.fit(train)
    available_prior = scaler.transform(train.tail(1))
    features_test = scaler.transform(holdout)
    ledgers = {}
    for name, g in [("fuzzy_tuned", best), ("fuzzy_untuned", DEFAULT)]:
        test_signals = signal(features_test, g)
        ledgers[name] = backtest(holdout, test_signals, spec, initial_signal=signal(available_prior, g)[0])
    ledgers["buy_and_hold"] = backtest(holdout, np.ones(len(holdout)), spec, initial_signal=1)
    summary = {
        "data_mode": "synthetic demonstration; not historical evidence" if sample else "user-supplied OHLC",
        "data_file": path.name, "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "train": {"first": str(train.Date.iloc[0].date()), "last": str(train.Date.iloc[-1].date()), "bars": len(train)},
        "test": {"first": str(holdout.Date.iloc[0].date()), "last": str(holdout.Date.iloc[-1].date()), "bars": len(holdout)},
        "assumptions": asdict(spec),
        "search": {"seed": seed, "generations": generations, "population": population, "folds": folds,
                   "train_fraction": train_fraction, "objective": "mean forward-fold strategy Sharpe, training dates only",
                   "history": history},
        "frozen_train_scaler": asdict(scaler),
        "test_macd_outside_train_range_bars": int(
            ((holdout.MACD < scaler.macd_min) | (holdout.MACD > scaler.macd_max)).sum()
        ),
        "baseline_gene": DEFAULT.tolist(), "best_gene": best.tolist(),
        "holdout_results": {name: metrics(ledger, spec) for name, ledger in ledgers.items()},
    }
    out.mkdir(exist_ok=True, parents=True)
    for name, ledger in ledgers.items():
        ledger.to_csv(out / (name + ".csv"), index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    data = p.add_mutually_exclusive_group()
    data.add_argument("--sample", action="store_true", help="Run the bundled synthetic demo (default)")
    data.add_argument("--data", type=Path, nargs="+", help="One or more OHLC CSV files")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--train-fraction", type=float, default=.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--population", type=int, default=20)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--fee-bps", type=float, default=5)
    p.add_argument("--slippage-bps", type=float, default=5)
    p.add_argument("--borrow-annual", type=float, default=.02)
    p.add_argument("--risk-free-annual", type=float, default=0)
    p.add_argument("--periods-per-year", type=int, default=52)
    a = p.parse_args(argv)
    synthetic = a.data is None
    files = a.data or [Path(__file__).resolve().parent / "fixtures" / "synthetic_weekly.csv"]
    try:
        spec = Assumptions(a.fee_bps, a.slippage_bps, a.borrow_annual, a.risk_free_annual, a.periods_per_year)
        names = [re.sub(r"[^a-zA-Z0-9_-]", "_", file.stem) or "input" for file in files]
        if len(set(n.casefold() for n in names)) != len(names):
            raise ValueError("Input files must have distinct basenames")
        for file, name in zip(files, names):
            target = a.out / name
            s = run(file, target, train_fraction=a.train_fraction, seed=a.seed, generations=a.generations,
                    population=a.population, folds=a.folds, spec=spec, sample=synthetic)
            print(f"{name}: {s['data_mode']}; holdout {s['test']['first']} to {s['test']['last']}")
            for model, m in s["holdout_results"].items():
                print(f"  {model}: {m['total_return']:+.2%} net return, Sharpe {m['annualized_sharpe']}")
            print(f"  Wrote {target / 'summary.json'}")
    except (ValueError, OSError, ArithmeticError) as exc:
        p.exit(2, f"Backtest error: {exc}\n")


if __name__ == "__main__":
    main()
