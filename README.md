# High-Frequency Trading System

<p align="center">
  <a href="#license"><img src="https://img.shields.io/badge/license-pending-0E7C66.svg" alt="License"></a> <a href="#paper-or-reference"><img src="https://img.shields.io/badge/paper-reference-1F4E79.svg" alt="Paper or reference"></a> <img src="https://img.shields.io/badge/language-Python-3776AB.svg" alt="Python">
</p>

<p align="center">
  <strong>Event-driven research infrastructure for intraday signals, backtesting, and execution analysis.</strong>
</p>

<p align="center">
  <img src="assets/readme-figure.png" alt="High-Frequency Trading System overview" width="100%">
</p>

The overview figure presents the repository as an event-driven trading pipeline, from market data and order-book features through risk checks, backtest execution, and performance diagnostics.

## Overview

High-Frequency Trading System is a modular research codebase for intraday market data handling, feature calculation, strategy backtesting, and performance analytics. The layout is close to a production research stack: data handlers feed factor functions, backtest utilities evaluate strategies, and reports summarize risk and return behavior.

## What Is Included

- `IntradayDataHandler.py`: intraday data access and preprocessing.
- `alpha_lib.py`, `factor_func.py`, `calc_factor.py`: alpha and factor construction utilities.
- `Backtester.py`, `BacktestUtils.py`, `stock_backtest.py`: backtest engine and helpers.
- `PerfUtils.py`: performance evaluation utilities.
- `web app/`: application-facing assets for inspecting results.

## Quick Start

1. `git clone git@github.com:Hik289/high-frequency-trading-system.git`
2. `python -m venv .venv && source .venv/bin/activate`
3. `python -m pip install -U pip numpy pandas scipy scikit-learn matplotlib`
4. Configure local market data paths, then start from `run.py` or `stock_backtest.py` depending on the experiment.

## Suggested Workflow

1. Start with the smallest runnable script or notebook listed above.
2. Keep raw data paths and credentials outside the repository.
3. Save generated figures, tables, and reports under the existing result folders.
4. When an experiment becomes stable, record the exact data window, parameters, and command used to reproduce it.

## Repository Map

- `assets/readme-figure.png`: README overview figure.
- Project scripts and notebooks: core research entry points.
- Result or report folders: generated artifacts used for analysis and review.

## Paper or Reference

No external paper link is currently attached to this project. For now, the code, notebooks, and notes in this repository are the primary reference artifact.

## License

No explicit license file is included yet. Add one before public reuse, redistribution, or package release.

## Maintenance Notes

- Add a pinned environment file if this project is prepared for external installation.
- Keep large datasets outside Git and document where each script expects them locally.
- Prefer small, named experiment outputs over overwriting shared result files.
