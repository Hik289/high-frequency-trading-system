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

**Figure 1.** The overview figure presents the repository as an event-driven trading pipeline, from market data and order-book features through risk checks, backtest execution, and performance diagnostics.

## Scope

This repository is organized as a conference-style research artifact for event-driven data handling, factors, backtesting, and diagnostics. High-Frequency Trading System is a modular research codebase for intraday market data handling, feature calculation, strategy backtesting, and performance analytics. The layout is close to a production research stack: data handlers feed factor functions, backtest utilities evaluate strategies, and reports summarize risk and return behavior.

The README is structured for fast inspection by reviewers and future collaborators: it states the artifact scope, the main entry points, the reproduction path, and the outputs that should be checked after a run.

## Artifact Contents

| Component | Role |
| --- | --- |
| `IntradayDataHandler.py` | intraday data access and preprocessing. |
| `alpha_lib.py`, `factor_func.py`, `calc_factor.py` | alpha and factor construction utilities. |
| `Backtester.py`, `BacktestUtils.py`, `stock_backtest.py` | backtest engine and helpers. |
| `PerfUtils.py` | performance evaluation utilities. |
| `web app/` | application-facing assets for inspecting results. |

## Reproduction Guide

1. `git clone git@github.com:Hik289/high-frequency-trading-system.git`
2. `python -m venv .venv && source .venv/bin/activate`
3. `python -m pip install -U pip numpy pandas scipy scikit-learn matplotlib`
4. Configure local market data paths, then start from `run.py` or `stock_backtest.py` depending on the experiment.

For a full rerun, record the data window, random seed, software versions, machine type, and command used for each experiment. Keep raw datasets outside Git unless they are small public fixtures.

## Experimental Workflow

| Stage | What to Check |
| --- | --- |
| Setup | Confirm local data paths, environment packages, and any MATLAB or notebook paths before running experiments. |
| Run | Execute the smallest script or notebook first, then scale to the full experiment once outputs match expectations. |
| Inspect | Compare generated figures, logs, tables, and saved result folders against the intended analysis. |
| Extend | Add new experiments as separate scripts or notebooks with explicit names instead of overwriting existing artifacts. |

## Expected Outputs

- Recreated figures, tables, notebooks, reports, or saved result files from the listed entry points.
- A clear mapping from each experiment command to its generated output location.
- Updated notes when a script depends on local data, private paths, or external software.

## Paper or Reference

No external paper link is currently attached to this project. For now, the code, notebooks, and notes in this repository are the primary reference artifact.

## Citation

If this repository supports academic work, cite the linked paper when available. Otherwise cite the repository version used in your experiment.

```bibtex
@misc{high_frequency_trading_system_artifact_2026,
  title = {{High-Frequency Trading System}},
  author = {Hik289},
  year = {2026},
  howpublished = {\url{https://github.com/Hik289/high-frequency-trading-system}},
  note = {Research artifact}
}
```

## License

No explicit license file is included yet. Add one before public reuse, redistribution, or package release.

## Reviewer Notes

| Item | Status |
| --- | --- |
| Code | Included in this repository. |
| Data | Expected to be configured locally unless a small fixture is committed. |
| Environment | Base dependencies are listed in the reproduction guide; pin a lockfile for archival release. |
| Results | Store generated artifacts under the existing result, report, log, or output folders. |
