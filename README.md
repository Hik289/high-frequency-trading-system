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

## Abstract

This repository is a conference-style artifact for event-driven intraday trading research infrastructure. It packages the code and notes needed to inspect the central research question: How do intraday factors, backtest rules, and risk checks interact in a repeatable pipeline? The emphasis is on transparent entry points, reproducible execution, and clear separation between code, local data, and generated outputs.

## Artifact at a Glance

| Item | Details |
| --- | --- |
| Research question | How do intraday factors, backtest rules, and risk checks interact in a repeatable pipeline? |
| Primary artifact | Data handlers, factor libraries, backtest utilities, and performance analytics. |
| Main entry points | `run.py`, `stock_backtest.py`, `Backtester.py`, `IntradayDataHandler.py` |
| Expected outputs | Backtest curves, factor diagnostics, and performance reports. |

## Repository Structure

| Item | Details |
| --- | --- |
| `IntradayDataHandler.py` | intraday data access and preprocessing. |
| `alpha_lib.py`, `factor_func.py`, `calc_factor.py` | alpha and factor construction utilities. |
| `Backtester.py`, `BacktestUtils.py`, `stock_backtest.py` | backtest engine and helpers. |
| `PerfUtils.py` | performance evaluation utilities. |
| `web app/` | application-facing assets for inspecting results. |

## Reproducibility Protocol

1. `git clone git@github.com:Hik289/high-frequency-trading-system.git`
2. `python -m venv .venv && source .venv/bin/activate`
3. `python -m pip install -U pip numpy pandas scipy scikit-learn matplotlib`
4. Configure local market data paths, then start from `run.py` or `stock_backtest.py` depending on the experiment.
5. Record the data window, random seed, software versions, machine type, and exact command used for any full rerun.
6. Store regenerated figures, tables, checkpoints, or reports under the existing result folders instead of overwriting raw inputs.

## Evaluation Protocol

| Step | Reviewer-facing check |
| --- | --- |
| Environment | Confirm the listed runtime or notebook environment starts without modifying tracked files. |
| Minimal run | Execute the smallest entry point before launching longer experiments. |
| Output check | Compare regenerated files with the expected figures, tables, logs, or reports named in this README. |
| Extension check | Add new runs as separate scripts, notebooks, or result folders with explicit names. |

## Expected Results

- The main scripts or notebooks should regenerate the project-specific artifacts listed in **Artifact at a Glance**.
- Outputs should be traceable to a command, parameter setting, and data window.
- Any private data path or machine-specific setting should be documented before sharing the artifact externally.

## Paper or Reference

No external paper link is currently attached to this project. For now, the code, notebooks, and notes in this repository are the primary reference artifact.

## Citation

If this repository supports a paper, cite the paper first and the artifact version second. If no paper is attached, cite the repository snapshot used in the experiment.

```bibtex
@misc{high_frequency_trading_system_artifact_2026,
  title = {{High-Frequency Trading System}},
  author = {Hik289},
  year = {2026},
  howpublished = {\url{https://github.com/Hik289/high-frequency-trading-system}},
  note = {Conference-style research artifact}
}
```

## License

No explicit license file is included yet. Add one before public reuse, redistribution, or package release.

## Reviewer Checklist

| Claim | How to inspect it |
| --- | --- |
| Code availability | Code and notebooks are present in the repository. |
| Reproducibility | The protocol above gives the expected setup and run order. |
| Result traceability | Generated outputs should live in named result, report, log, or output folders. |
| Extensibility | New experiments should preserve existing artifacts and add clearly named outputs. |
