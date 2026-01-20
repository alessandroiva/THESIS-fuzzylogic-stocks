# Fuzzy Logic-Based Optimization of Long-Short Equity Strategies

This repository contains resources related to the thesis titled **"An Approach to Optimize Long-Short Equities Using Fuzzy Logic and Metaheuristic Techniques."** The work focuses on applying fuzzy logic combined with metaheuristic algorithms to enhance long-short equity trading strategies.

## 📁 Repository Contents

- **📄 Thesis Document**  
  `thesis/An approach to optimize long-short equities using Fuzzy Logic and metaheuristic techniques.pdf`  
  A detailed thesis outlining the research, methodology, and results.

- **💻 Source Code** (`src/`)
  Modularized Python code implementing the trading strategies:
  - `src/fuzzy_logic.py`: Defuzzification and fuzzy variable definitions.
  - `src/technical_analysis.py`: RSI, MACD, STO calculation logic.
  - `src/optimization.py`: Genetic Algorithm using PyGAD.
  - `src/evaluation.py`: Backtesting and metric calculation.
  - `src/utils.py`: Data loading utilities.

- **📊 Analysis Notebooks** (`notebooks/`)
  - `EDA.ipynb`: Exploratory Data Analysis.
  - `thesiscodedef.ipynb`: Original prototyping notebook.

## 🚀 Usage

### Requirements
- Python 3.8+
- pandas, pandas_ta, skfuzzy, fuzzy_expert, pygad, matplotlib, numpy

### Running the Optimization

To run the full optimization pipeline for all stocks:

```bash
python main.py
```

**Note**: The script expects a `time_series/` directory containing weekly CSV data files for the target stocks (e.g., `Apple_weekly.csv`, `Chevron_weekly.csv`, etc.). Make sure this directory exists in the project root.

