import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
from main import run
from src.evaluation import Assumptions
from src.fuzzy_logic import DEFAULT, RULES, Scaler, fuzzy_scores, signal
from src.technical_analysis import FEATURES, technical_append
from src.utils import chronological_split, read_prices, validate_prices

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "fixtures" / "synthetic_weekly.csv"


class PipelineTests(unittest.TestCase):
    def test_bad_ohlc_and_duplicate_dates_fail(self):
        f = pd.read_csv(FIXTURE).head(3)
        with self.assertRaisesRegex(ValueError, "Missing CSV columns"):
            validate_prices(f.drop(columns="Open"))
        with self.assertRaisesRegex(ValueError, "one row per date"):
            validate_prices(pd.concat([f, f]))
        f.loc[0, "High"] = f.loc[0, "Low"]
        with self.assertRaisesRegex(ValueError, "inside"):
            validate_prices(f)
        f.loc[0, "Date"] = "01/02/2025"
        with self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
            validate_prices(f)

    def test_sort_and_split_dates(self):
        f = pd.read_csv(FIXTURE).iloc[::-1]
        df = technical_append(validate_prices(f))
        train, test = chronological_split(df, .8)
        self.assertLess(train.Date.max(), test.Date.min())
        self.assertEqual(len(train) + len(test), len(df))

    def test_features_are_invariant_to_appending_future_prices(self):
        raw = read_prices(FIXTURE)
        short = technical_append(raw.iloc[:100])
        long = technical_append(raw)
        pd.testing.assert_frame_equal(short, long.iloc[:len(short)])

    def test_flat_prices_have_defined_indicators(self):
        df = read_prices(FIXTURE)
        df[["Open", "High", "Low", "Close"]] = 100.
        out = technical_append(df)
        self.assertGreater(len(out), 20)
        np.testing.assert_allclose(out[FEATURES], np.tile([50., 0., 50.], (len(out), 1)))

    def test_small_and_constant_macd_do_not_collapse(self):
        f = pd.DataFrame({"RSI":[20,80], "MACD":[-.34,.47], "STO":[20,80]})
        scaler=Scaler.fit(f)
        a=scaler.transform(f)
        np.testing.assert_allclose(a[:, 1],[0,1])
        f["MACD"]=.01
        b=Scaler.fit(f).transform(f)
        np.testing.assert_allclose(b[:, 1],.5)
        self.assertTrue(np.isfinite(fuzzy_scores(b,DEFAULT)).all())

    def test_no_conflicting_premises_and_overbought_low_macd_sells(self):
        premises=[p for p,a in RULES]
        self.assertEqual(len(premises),len(set(premises)))
        np.testing.assert_equal(signal(np.array([[.85,.15,.85]]),DEFAULT),[-1])

    def test_seed_reproducibility_and_no_holdout_fit(self):
        opts=dict(train_fraction=.8,seed=13,generations=2,population=5,folds=3,spec=Assumptions(),sample=True)
        with tempfile.TemporaryDirectory() as td:
            tmp=Path(td)
            base=run(FIXTURE,tmp/"a",**opts)
            again=run(FIXTURE,tmp/"b",**opts)
            self.assertEqual(base,again)
            frame=pd.read_csv(FIXTURE)
            scale=np.linspace(1.02,1.25,12)
            frame.loc[frame.index[-12:],["Open","High","Low","Close"]] *= scale[:,None]
            altered=tmp/"altered.csv"
            frame.to_csv(altered,index=False)
            other=run(altered,tmp/"c",**opts)
            for k in ("best_gene","search","frozen_train_scaler"):
                self.assertEqual(base[k],other[k])
            self.assertNotEqual(base["holdout_results"],other["holdout_results"])

    def test_cli_runs_from_fresh_directory_and_reports_bad_input(self):
        with tempfile.TemporaryDirectory() as t:
            td=Path(t)
            cmd=[sys.executable,str(ROOT/"main.py")]
            p=subprocess.run(cmd+["--sample","--out",str(td/"out"),"--generations","1","--population","4"],
                             cwd=td,capture_output=True,text=True,check=True)
            self.assertIn("synthetic demonstration",p.stdout)
            output=td/"out"/"synthetic_weekly"
            data=json.loads((output/"summary.json").read_text())
            self.assertEqual(set(data["holdout_results"]),{"fuzzy_tuned","fuzzy_untuned","buy_and_hold"})
            for name in data["holdout_results"]:
                x=pd.read_csv(output/(name+".csv"))
                self.assertEqual(x.Date.iloc[0],data["test"]["first"])
                self.assertEqual(x.Date.iloc[-1],data["test"]["last"])
                self.assertEqual(len(x),data["test"]["bars"])
            p=subprocess.run(cmd+["--data",str(td/"missing.csv")],cwd=td,capture_output=True,text=True)
            self.assertEqual(p.returncode,2)
            self.assertIn("Backtest error:",p.stderr)
            self.assertNotIn("Traceback",p.stderr)
