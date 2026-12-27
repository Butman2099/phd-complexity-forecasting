# Complexity indicators of financial crashes and their use in trend and volatility forecasting

Code of the computational framework of the PhD dissertation

> Andrii Bielinskyi. *Моделювання фінансово-економічних процесів із застосуванням штучного інтелекту та теорії складних систем* [Modeling financial and economic processes using artificial intelligence and complex systems theory]. PhD dissertation, Kyiv National Economic University named after Vadym Hetman, Kyiv, 2026. Supervisor: Prof. Andriy Matviychuk.

The repository follows the chapters of the dissertation. Three assets are studied: S&P 500, BTC-USD and Brent crude oil. **Start with [`notebooks/00_start.ipynb`](notebooks/00_start.ipynb)**: the notebooks explain every file, run the scripts and compare every computed table with the printed one, cell by cell.

- **`chapter1/`**: descriptive statistics and tests of the three markets (stylized facts, tail index, long memory, drawdowns) and the figures of Chapter 1.
- **`chapter2/`**: complexity indicators and crash precursors. The chapter computes 78 indicators of four families in a sliding price window: 20 entropy measures, 17 multifractal (MF-DFA) measures, 15 recurrence quantification measures and 26 measures of the natural visibility graph. It builds one catalogue of crash and critical events for the three markets. Under a protocol fixed in advance, it tests the indicators as precursors: the AUC of the indicator change, a circular-shift null, corrections for multiple testing, checks in "clean" windows and an out-of-sample signal rule. A confirmatory test within the explosive-growth (bubble) regime has its own protocol.
- **`chapter3/`**: forecasting with the indicators as features. Two tasks are solved: trend direction as binary classification, with three labelling methods, and realized volatility (ln RV) as regression. The horizons are 5, 14, 21, 42 and 63 days. The models are seven classical machine-learning models, four hybrid deep architectures (LSTM-FCN, GRU-FCN, MACNN, TapNet), five reference networks and econometric baselines (HAR, HAR + VIX, GARCH). They are evaluated on the last 20 % of each sample with yearly walk-forward refits, under a pre-registered protocol (version 3.0). For volatility at h = 5, 14 and 21, protocol v3.0 adopts the results of protocol v2.0 unchanged.

The repository holds the code behind the results reported in the dissertation, from the raw price series to every computed table, figure and number of Chapters 1–3 and of Appendices Г, Д and Е. Earlier experiments are left out, and so is every function, branch and file that the final computations do not call.

Every script starts with a header (in Ukrainian) that says which part of the dissertation it serves (subsection, formulas, tables, figures), what it reads, what it writes and how to run it. Identifiers and this README are in English; a summary in Ukrainian is at the end.

## Contents

```
README.md                  this file
LICENSE                    MIT licence (code)
LICENSE-CC-BY-4.0.txt      CC BY 4.0 (protocols, documentation)
CITATION.cff               how to cite
verify_checksums.py        checks the files against the SHA-256 checksums in the lock files
notebooks/                 Jupyter notebooks (in Ukrainian) that explain and run the code, see "Notebooks"
common/
  figstyle.py              common style of the figures (SciencePlots, Times New Roman, sizes in cm)
  tables.py                builds every computed table from the result files and compares it with the printed one
  printed_tables.json      cells of the tables as printed in the dissertation
  import_results.py        copies data and results from the author's working folders
chapter1/
  scripts/                 10_stylized_facts.py (tables 1.2 and 1.4), 80_figs_1.py (figures 1.1–1.7)
chapter2/
  requirements_r2.txt      package versions (Python 3.13)
  run_*.sh                 batch files that ran the long steps in two processes
  data/README.md           data sources and how to obtain them
  data/brent_eia_rbrte.csv the Brent series (EIA) in the vintage of 16.09.2026, on which all Brent results are computed
  events/                  inputs compiled by hand (earlier event catalogues, dated external triggers) and the final catalogue
  scripts/                 numbered pipeline 00–95 (see "Running"); 80–82 draw the figures
  validation/              validation protocol, protocol of the bubble-regime test (P4), lock files
chapter3/
  requirements_r3.txt      data, features, labels and analysis (Python 3.13, CPU)
  requirements_pc.txt      model training on the PC (with PyTorch 2.14.1 for CUDA 12.6, installed by run_pc.bat)
  pip_freeze_pc_vol.txt    full package list of the training environment
  run_pc.bat               Windows runner of the training jobs: setup, vol_setup, vol (v2.0), u3 (v3.0) and their status
  protocol/                experiment protocols v2.0 and v3.0 and their lock files
  scripts/
    common.py, 10–40       data, features, labels, splits
    53–56, 80              numbers, tables and figures of subsection 3.1 and further numbers of the text
    uni/                   protocol v3.0: labels for five horizons, classical and deep models for both tasks, baselines
    vol/                   protocol v2.0: volatility targets, models, validation scheme, metrics
    exp/, exp_d/           shared modules: data access, model spaces, networks, walk-forward split
    ana/ana.py, ana_u/     analysis of the test period (metrics, tests, economic evaluation, verdicts) and figures 3.5–3.14
    check/                 checks of labels, look-ahead, code and environment before the computations
```

The folder names of `chapter3/scripts` reflect the history of the experiment: `exp/` and `exp_d/` hold modules written first and reused by both final protocols, `vol/` holds protocol v2.0 (volatility), `uni/` the final protocol v3.0 ("unified" scheme for both tasks), `ana_u/` its analysis. The names are kept because the lock files record the files by path.

## Where each result of the dissertation comes from

The scripts below write CSV and JSON files. `common/tables.py` turns these files into the tables exactly as printed: `python common/tables.py` rebuilds 40 tables (9 806 cells) and reports every cell that differs from the dissertation (none does, 22.12.2026). Tables without computed values (reviews, definitions, parameter lists: 1.1, 1.3, 1.5–1.9, 2.3–2.6, 2.10, 2.13, 2.14, 3.1, 3.6–3.9) are not included; the numbers quoted in table 2.13 come from the files listed for it. Figures are drawn by the figure scripts exactly as printed. Paths are relative to the chapter folder.

### Chapter 1

| Result | Script | Output |
|---|---|---|
| Table 1.2, volatility and drawdown rows of table 1.4, falls quoted in subsection 1.2 | `10_stylized_facts.py` | `results/stylized_facts.json`, `results/drawdowns.csv` |
| Figures 1.1–1.7 | `80_figs_1.py` | `fig/` |

Chapter 1 was written on the data of 16.09.2026, which are the Chapter 2 series cut at an earlier date. In the BTC-USD file of that day the price of 15.09.2026 was missing and the last price was not final; the script restores both differences explicitly. With the final series (`--final`) only the number of returns (4 382 instead of 4 381), the standard deviation (3.485 instead of 3.486), the skewness (−0.71 instead of −0.70) and the Jarque–Bera statistic (26 476 instead of 26 460) of BTC-USD change.

### Chapter 2

| Result | Script | Output |
|---|---|---|
| Table 2.1, data quality | `01_data.py`, `06_tables.py` | `data/series_*.csv`, `data/quality.json`, `events/table_2_1.csv` |
| Table 2.2, catalogue of main events; tables Г.4–Г.6 | `02_events.py` (library), `04_catalog.py`, `04b_bubble.py`, `05_finalize.py`, `06_tables.py` | `events/catalog_all.csv`, `catalog_main_final.csv`, `table_2_2.csv`, `prev_match_detail.csv` |
| Calibration of the event rule, tables Г.1–Г.3 | `03_calibrate.py`, `03b_joint.py` | `events/calib_*.csv`, `calib_choice.json` |
| Tables 2.3–2.6, formulas (2.6)–(2.28): the 78 indicators | `30_indicators.py`, `32_compute.py` | `indicators/*_indicators.parquet` |
| Check against the textbook labs (subsection 2.1) | `31_check_labs.py` | `indicators/check_labs.csv` |
| Size of the tests on synthetic indicators (subsection 2.1, protocol table П.1) | `21_protocol_sim.py`, `21b_protocol_size_extra.py` | `validation/protocol_sim*.csv` |
| Tables 2.8, 2.12, 2.13, Г.7, Г.9: AUC, corrections, H3, H4, signal rule | `20_validation_lib.py` (library), `40_validation_run.py` | `validation/results_*.csv`, `summary.json` |
| Sensitivity checks S1–S9, table Г.8 | `41_sensitivity.py`, `70_levelA_extra.py` | `validation/sens_*.csv`, `results_origin_diff_A.csv` |
| Reaction to the event, formula (2.36) | `50_reaction.py` | `validation/reaction_*.csv` |
| Subsection 2.2: correlations, groups, M_eff (2.37), spectra, ROC; tables 2.9–2.10 | `63_ch22_analysis.py` | `validation/ch22_*.csv`, `ch22_spectra.npz` |
| Bubble and no-bubble events (figure 2.20, input of P4) | `66_bubble_groups.py` | `validation/bubble_groups*.csv` |
| Similarity groups G1–G9 and event profiles, formula (2.35) | `67_event_profiles.py` | `validation/ch22_simgroups.csv`, `ch22_profiles*` |
| Tables 2.7 and 2.11 | `71_event_stats.py` | `validation/ch22_event_stats*.csv` |
| Subsection 2.3: six events in two windows, visibility-graph numbers | `72_ch23_windows.py`, `73_ch23_numbers.py` | `validation/ch23_*.csv`, `ch23_numbers.json` |
| Test within the explosive-growth regime (P4, subsection 2.3) | `90_p4_regime.py`–`95_p4_verify.py`, `bsadf.py` | `validation/p4/` |
| Figures 2.1–2.5 / 2.6–2.20 / Д.1–Д.12 | `80_figs_21.py` / `81_figs_22_23.py` / `82_figs_appendix_d.py` | `fig/` |

### Chapter 3

| Result | Script | Output |
|---|---|---|
| Table 3.1, feature space | `10_data.py`, `20_features.py` | `features/*_raw.parquet`, `feature_list.csv` |
| Table 3.2, labels for five horizons, formulas (3.4)–(3.9) | `uni/u10_labels.py` | `labels/u3/` |
| Targets (3.10)–(3.12), HAR regressors | `vol/targets.py` | — (library) |
| Tables 3.3, 3.5 and numbers of subsection 3.1 | `53_ch31_numbers.py`, `exp_d/wf.py` | `analysis/u3/ch31_numbers.json` |
| Table 3.4, number of network parameters | `54_net_params.py` | `analysis/u3/ch31_params.json` |
| Models and training (tables 3.4, 3.6) | `exp/ml.py`, `uni/mlu.py`, `vol/mlv.py`, `exp/dl.py`, `uni/dlu.py`, `vol/dlv.py`; runners `vol/run_*.py` (v2.0) and `uni/run_u_*.py` (v3.0) | `results/` |
| Tables 3.10–3.12, Е.1, Е.2, Е.8, Е.10 (direction) | `ana_u/a40_load.py`, `a41_dir.py`, `a44_summary.py` | `analysis/u3/dir_*.csv`, `*_rules.csv` |
| Tables 3.14–3.16, Е.4–Е.6, Е.9 (volatility) | `ana_u/a42_vol.py`, `a44_summary.py` | `analysis/u3/vol_*.csv` |
| Tables 3.13, 3.17, Е.3: economic evaluation, DSR, PBO | `ana_u/a43_econ.py` | `analysis/u3/econ_*.csv`, `dsr_*.csv`, `pbo_*.csv` |
| Table Е.7, Parkinson check (BTC-USD) | `vol/pk_select.py`, `ana_u/a45_parkinson.py` | `analysis/u3/pk.csv` |
| Further numbers of the text (subsections 3.1–3.3) | `55_indicator_redundancy.py`, `56_ch3_text_numbers.py` | `analysis/u3/indicator_redundancy.csv`, console |
| Figures 3.1–3.4 / 3.5–3.9 / 3.10–3.14 | `80_figs_31.py` / `ana_u/a46_figs_3_2.py` / `ana_u/a47_figs_3_3.py` | `fig/` |

## Relation to Appendix В

Appendix В of the dissertation prints excerpts of the code (listings В.1–В.10). Every statement of the listings is identical to a statement of the files below; this is checked on the syntax tree, without docstrings. The listings are set compactly to fit the page: several short statements may share a line, long lines are wrapped, and docstrings and comments are shortened.

| Listing | Content | Files |
|---|---|---|
| В.1 | 78 complexity indicators and control quantities in a sliding price window | `chapter2/scripts/30_indicators.py`, `32_compute.py` |
| В.2 | Detection and classification of crash and critical events; bubble flag | `chapter2/scripts/02_events.py`, `bsadf.py`, `04b_bubble.py` |
| В.3 | Precursor validation: change statistic, circular-shift test, multiple-testing corrections, signal rule | `chapter2/scripts/20_validation_lib.py` |
| В.4 | Test within the explosive-growth regime: daily regime flag, classes of days, composite indicator | `chapter2/scripts/90_p4_regime.py`, `91_p4_lib.py`, `93_p4_run.py` |
| В.5 | Direction labels by three methods, the 25 % rule, volatility target | `chapter3/scripts/uni/u10_labels.py`, `vol/targets.py` |
| В.6 | Unified validation scheme: split with a buffer, yearly refit blocks, protocol lock, feature processing | `chapter3/scripts/exp_d/wf.py`, `vol/wfv.py`, `uni/uni.py`, `exp/r3.py` |
| В.7 | Classical models: hyperparameter spaces, training, choice of configuration, refits on the test period | `chapter3/scripts/exp/ml.py`, `uni/mlu.py`, `uni/run_u_ml.py` |
| В.8 | Deep architectures, output layers, training loop | `chapter3/scripts/exp/dl.py`, `vol/dlv.py`, `exp/run_dl_macnn_sigmoid.py`, `uni/dlu.py` |
| В.9 | Statistical comparison of forecasts: block bootstrap, Diebold–Mariano test, model confidence set, Page test, Mincer–Zarnowitz regression | `chapter3/scripts/ana_u/au.py`, `ana/ana.py`, `vol/vol_ana.py`, `vol/volm.py` |
| В.10 | Economic evaluation: strategies, deflated Sharpe ratio, probability of backtest overfitting | `chapter3/scripts/ana/ana.py`, `vol/vol_ana.py`, `ana_u/a43_econ.py` |

## What is not included

- **Price series and everything derived from them**: indicator series, features, labels, fold files, forecasts, metrics. The one exception is the Brent series of 16.09.2026 (`chapter2/data/brent_eia_rbrte.csv`): later vintages of the source no longer contain 890 of its days. See `chapter2/data/README.md` for the sources and a download script.
- **Code of superseded experiments**: protocol v1.0 of Chapter 3 (its runners, analysis and robustness checks), the pilots of protocol v2.0, the IAAFT surrogate tests and the control-series residual level of the Chapter 2 precursor tests.
- **Working records**: scripts that assemble the text (Word documents), internal audit scripts that recomputed the analysis independently, timing benchmarks, and the working logs kept during the computations.

## Kept for the final pipeline

A few parts belong to earlier stages but stay, because the final code reads them or because a locked protocol requires them.

- **`chapter2/scripts/21_protocol_sim.py`** checks the size and power of the tests on synthetic indicators before the indicators were computed. As fixed in the validation protocol, it also checks the test of the change beyond a control series.
- **The Chapter 2 validation protocol** still describes the surrogate level and the control-series residual level. The protocol text is fixed, so it is kept unchanged; `protokol_validatsii.md` is its template and `Протокол_валідації_передвісників.md` the filled-in text (both are locked). The dissertation reports the AUC of the indicator change itself; hypothesis H4 is tested on the residual after removing the change of Δα only, as computed by `40_validation_run.py asset`. The same holds for the P4 protocol (`validation/p4/protokol_p4_template.md` and `validation/Протокол_П4_сигнал_бульбашки.md`).
- **`chapter2/scripts/66_bubble_groups.py`** also computes the residual after the control quantities next to the reported AUC: its outputs `validation/bubble_groups*.csv` are inputs of the bubble-regime test, recorded in `p4_lock.json`.
- **`chapter3/scripts/21_ffd.py`.** The final models do not use fractional differentiation. The script still defines the sample (its first day) and writes `features/{A}_X.parquet` and `ffd_meta.csv`, which protocols v2.0 and v3.0 read and lock. For the same reason `30_labels.py` (`labels/{A}_labels.parquet`) and `40_folds.py` (`folds/`) stay.
- **`chapter3/scripts/exp/` and `exp_d/`.** These modules were written for protocol v1.0 and are reused by v2.0 and v3.0: `r3.py`, `ml.py`, `dl.py`, `run_dl_macnn_sigmoid.py` (the MACNN block with a sigmoid attention gate) and `wf.py`.

## Installation

The computations ran in three environments (Appendix В, table В.1):

| Environment | Used for | Python | Versions |
|---|---|---|---|
| Chapter 2 | indicators, events, validation | 3.13 | `chapter2/requirements_r2.txt` |
| Chapter 3, CPU | data, features, labels, folds, analysis | 3.13 | `chapter3/requirements_r3.txt` (PyTorch CPU build) |
| Chapter 3, GPU | training of all models | 3.14 | `chapter3/requirements_pc.txt` + `torch==2.14.1` (CUDA 12.6), `arch==8.0.0`, `statsmodels==0.15.0`; full list `chapter3/pip_freeze_pc_vol.txt` |

```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r chapter2/requirements_r2.txt            # or chapter3/requirements_r3.txt
pip install xlrd yfinance                              # Chapter 2 data: 00_download.py, 01_data.py (reading the EIA .xls)
pip install -r notebooks/requirements_notebooks.txt    # notebooks, figures (SciencePlots 2.2.2), tabulate (chapter3/scripts/ana_u/a44_summary.py)
```

On Windows, run `set PYTHONUTF8=1` first: some scripts open text files without naming the encoding, and the default there is not UTF-8. pandas also writes CSV files with CRLF line ends on Windows, so the checksums of regenerated CSV files differ from the recorded ones although the values are equal; for the guarded steps use the original data files or run the pipeline under Linux or WSL.

The figure scripts use the Times New Roman font (part of Windows; on Linux, the Microsoft core fonts package). `run_pc.bat setup` creates the Windows training environment in `%LOCALAPPDATA%\r3_venv`. `run_pc.bat vol_setup` adds `arch` and `statsmodels`.

## Notebooks

| Notebook | Content | Environment |
|---|---|---|
| `00_start.ipynb` | set-up, data, checksums, comparison of all tables, index of files | any |
| `1_1_stylizovani_fakty.ipynb` | stylized facts and market characteristics | Chapter 2 or 3 |
| `2_1_dani_i_kataloh_podii.ipynb` | price series, event rule and its calibration, event catalogue | Chapter 2 |
| `2_2_indykatory_skladnosti.ipynb` | the 78 indicators in a sliding window | Chapter 2 |
| `2_3_perevirka_peredvisnykiv.ipynb` | validation of the precursors, sensitivity checks, reaction to the event | Chapter 2 |
| `2_4_hrupy_profili_reaktsiia.ipynb` | similarity groups, event profiles, figures of Chapter 2 and Appendix Д | Chapter 2 |
| `2_5_rezhym_bulbashky.ipynb` | test within the explosive-growth regime (P4) | Chapter 2 |
| `3_1_dani_oznaky_tsili.ipynb` | features, labels, volatility target, validation scheme | Chapter 3, CPU |
| `3_2_modeli_i_navchannia.ipynb` | models and training; retraining of a sample against the stored forecasts | Chapter 3, CPU |
| `3_3_prohnoz_napriamu.ipynb` | direction forecasts on the test period | Chapter 3, CPU |
| `3_4_prohnoz_volatylnosti.ipynb` | volatility forecasts on the test period | Chapter 3, CPU |

The notebooks hold no computing code of their own: they show functions from the script files, run the scripts and read the results, so the code in a notebook is always the code that produced the dissertation. They are stored with their outputs and can be read without running anything. A script whose results already exist is skipped; `force=True` or the environment variable `NB_FORCE=1` recomputes it. The data and results come either from the pipeline below or, on the author's computer, from `python common/import_results.py`.

## Running

Scripts are run from the chapter folder (`chapter2/` or `chapter3/`). They locate their files relative to their own location. Two environment variables can override this:

- `R3_ROOT` is the absolute path of `chapter3/`; by default it is the folder that contains `scripts/`. `run_pc.bat` sets it.
- `R2_ROOT` is the path of `chapter2/`. Chapter 3 reads the Chapter 2 series, indicators and event catalogue from it. By default this is the sibling folder `../chapter2`.

### Chapter 2

```
cd chapter2
python scripts/00_download.py                     # raw series -> data/ (see data/README.md)
python scripts/01_data.py                         # series, quality checks (table 2.1)
python scripts/03_calibrate.py; python scripts/03b_joint.py      # calibration of the event rule (02_events.py is the library)
python scripts/04_catalog.py; python scripts/04b_bubble.py; python scripts/05_finalize.py   # event catalogue, BSADF, origin
python scripts/06_tables.py                       # tables 2.1, 2.2, reproduction of earlier catalogues
python scripts/21_protocol_sim.py; python scripts/21b_protocol_size_extra.py   # size of the tests on synthetic indicators
python scripts/31_check_labs.py                   # implementations vs. the textbook labs (needs the lab data)
bash run_compute.sh; python scripts/32_compute.py merge          # 78 indicators, two processes, resumable
python scripts/34_qc.py                           # quality control of the indicators (not reported)
python scripts/40_validation_run.py asset SPX     # also BTC, BRENT: AUC, intervals, H4, lead time (run_validation.sh)
python scripts/40_validation_run.py pooled; python scripts/40_validation_run.py final
python scripts/41_sensitivity.py S1               # ... S8, then: python scripts/41_sensitivity.py summary (run_sens.sh)
python scripts/70_levelA_extra.py                 # difference between endogenous and exogenous events; S9
python scripts/50_reaction.py asset SPX           # ... BTC, BRENT, then pooled and final (run_reaction.sh)
python scripts/63_ch22_analysis.py; python scripts/66_bubble_groups.py
CTRLS=SigmaW,KurtW,RetW SUF=_trend python scripts/66_bubble_groups.py
python scripts/67_event_profiles.py; python scripts/71_event_stats.py
python scripts/72_ch23_windows.py; python scripts/73_ch23_numbers.py
# test within the bubble regime, P4 (protocol validation/Протокол_П4_сигнал_бульбашки.md)
python scripts/90_p4_regime.py run SPX            # daily regime flag; also BTC, BRENT
python scripts/92_p4_sim.py                       # checks on synthetic indicators; 92b_p4_sim_family.py and
python scripts/92c_p4_sim_size.py                 #   92c_p4_sim_size.py take the arguments given in their headers
python scripts/93_p4_run.py counts                # numbers of days and events (one of the locked inputs)
python scripts/93_p4_run.py main                  # runs only if the checksums match validation/p4/p4_lock.json
python scripts/95_p4_verify.py results            # independent recomputation of the primary test
# figures
python scripts/80_figs_21.py; python scripts/81_figs_22_23.py; python scripts/82_figs_appendix_d.py
```

On freshly downloaded data and the included Brent vintage of 16.09.2026, steps 01–05 reproduce the series and the event catalogue byte for byte; see `chapter2/data/README.md`. The environment variables `R_SHIFT`, `B_BOOT` (`40`, `50`) and `R_SENS` (`41`) reduce the number of circular shifts and bootstrap samples for a quick trial run.

### Chapter 3

```
cd chapter3
python scripts/10_data.py                         # Yahoo Finance via ml4t-data, OHLC and exogenous series
python scripts/20_features.py; python scripts/21_ffd.py; python scripts/30_labels.py; python scripts/40_folds.py
python scripts/check/leak_check.py                # look-ahead check of the features
python scripts/check/labels_check.py              # library labels vs. an independent implementation
# protocol v2.0: realized volatility, h = 5, 14, 21
run_pc.bat vol                                    # on the GPU PC: environment check, baselines, classical models, networks, Parkinson check
# protocol v3.0: direction for all horizons, volatility for h = 42, 63, gradient boosting for all horizons
python scripts/uni/u10_labels.py                  # labels for h = 5, 14, 21, 42, 63
run_pc.bat u3                                     # on the GPU PC: environment check, baselines, classical models (3 CPU windows), networks (GPU window)
python scripts/ana_u/a40_load.py; python scripts/ana_u/a41_dir.py; python scripts/ana_u/a42_vol.py
python scripts/ana_u/a43_econ.py; python scripts/ana_u/a44_summary.py   # -> analysis/u3/summary_u3.md
python scripts/ana_u/a45_parkinson.py             # Parkinson check (table Е.7)
python scripts/53_ch31_numbers.py; python scripts/54_net_params.py      # numbers and tables of subsection 3.1
python scripts/55_indicator_redundancy.py; python scripts/56_ch3_text_numbers.py   # further numbers of the text
python scripts/80_figs_31.py; python scripts/ana_u/a46_figs_3_2.py; python scripts/ana_u/a47_figs_3_3.py   # figures
```

`ana_u/` analyses both tasks: it reads the v2.0 forecasts for volatility at h ≤ 21 and the v3.0 forecasts for the rest. `scripts/check/check_u.py`, `check_u_pc.py`, `check_vol_targets.py` and `check_vol_pc.py` are the code and environment checks run before the fixation and at the start of `run_pc.bat vol` / `u3`. On Linux, call the Python command lines from `run_pc.bat` directly.

## Pre-registration and checksums

Every protocol was fixed before the computation it governs. The lock files record the SHA-256 checksums of the protocol text, of the code and of the input data that the protocol uses. A change after the fixation is recorded in the lock file as an amendment: its date, its reason and the new checksums of the changed files. The earlier checksums stay in the file.

| Protocol | Lock file | Fixed (UTC) | Amendments |
|---|---|---|---|
| Validation of precursors (Chapter 2) | `chapter2/validation/protocol_lock.json` | 13.10.2026, before the indicators were computed | 05.12.2026 |
| P4, bubble regime (Chapter 2) | `chapter2/validation/p4/p4_lock.json` | 13.11.2026 | 05.12.2026 |
| Chapter 3, v2.0 (volatility, h = 5, 14, 21) | `chapter3/protocol/protocol_lock_v2.json` | 24.10.2026 | 24.10.2026, 05.12.2026 |
| Chapter 3, v3.0 (final) | `chapter3/protocol/protocol_lock_v3.json` | 25.10.2026 | 25.10.2026 (two, before the computation), 05.12.2026 |

```
python verify_checksums.py            # add --verbose for one line per file
```

All code and protocol files in this repository match the last checksums recorded in the lock files; files removed by an amendment are reported as removed, and data files as not included. The protocols of v2.0 and v3.0 mention protocol v1.0, its checks, the pilots and the log of deviations as the history of the experiment; these files are not part of this repository.

### The amendment of 05.12.2026

After all computations were finished, the code was prepared for publication. Each lock file records the result in one amendment dated 05.12.2026: the new checksums of the changed files, and the checksum `null` for a removed file. The checksums recorded before that date identify the code that produced the results of the dissertation. In `chapter2/scripts/20_validation_lib.py` that code already differed from the version fixed on 13.10.2026: on the day of the fixation, before any validation result was examined, the circular-shift null was made faster without changing its results.

The amendment covers two kinds of change.

1. **Removal of unused code.** Functions, branches and files that the final computations do not call were removed, also from locked files: the IAAFT surrogates and the control-series residual level of Chapter 2, protocol v1.0 of Chapter 3 with its training loop and grid, the pilots of protocol v2.0 and the alternative feature processing they tested, and the CNTC network. Both versions of the code were run on the same inputs:
   - **Chapter 2**: steps `asset`, `pooled` and `final` of `40_validation_run.py`, checks S1 and S6 and the summary of `41_sensitivity.py`, all steps of `50_reaction.py` and `21_protocol_sim.py`, with reduced numbers of shifts and bootstrap samples. Every table that remains is identical; the tables of the removed levels and their columns are absent.
   - **Chapter 3**: the feature matrices of the three assets are identical. Validation-only runs (`--folds_only`) of the classical models and gradient boosting, of the baselines (HAR, HAR + VIX, GARCH, naive and mean forecasts) and of the networks LSTM-FCN, GRU-FCN, MACNN, TapNet and FCN, for both tasks, give identical forecasts.
2. **Formatting and documentation.** All code was reformatted automatically (black, one statement per line, lines of at most 120 characters) and given headers, docstrings and comments that refer to the formulas, tables and figures of the dissertation. The syntax tree of every file without its docstrings is identical before and after this step, so the computations cannot have changed.

The guarded scripts compute on the test period only if the checksums of the protocol, the code **and the data** match the last checksums of the lock file. These are `93_p4_run.py main` in Chapter 2 and the training runners of v2.0 and v3.0 in Chapter 3. If your regenerated data differ, these scripts stop. This includes differences in the last binary digit: in another software environment, `21_ffd.py` can give feature matrices `chapter3/features/*_X.parquet` whose values differ from the locked ones by about 10⁻¹⁵, so their checksums differ; the original code behaves the same way. To run the pipeline on your own data, move the original lock file aside and fix your own protocol with `scripts/94_p4_protocol_build.py lock`, `scripts/vol/lock_protocol_v2.py` or `scripts/uni/lock_protocol_v3.py`. In Chapter 3, validation-only runs (`--folds_only`) work without a lock file.

### Changes of 22.12.2026

No locked file was changed. The whole analysis was run again from this repository in a clean environment (see "Reproducibility check").

- **Error fixed.** `chapter3/scripts/ana_u/a42_vol.py` called the function `mse_var` (MSE of the variance forecast, formula (3.28)), which the clean-up of 05.12.2026 had removed from `vol/volm.py`, so the script stopped. The function is now in `ana_u/au.py`; the results are those of the dissertation.
- **Missing dependency.** `ana_u/a44_summary.py` needs `tabulate`; it is now listed in `notebooks/requirements_notebooks.txt`.
- **Added**: the code of Chapter 1, the notebooks, `common/tables.py`, `common/printed_tables.json`, `common/import_results.py`.
- **Corrected**: the period of the 890 days missing from later EIA vintages (one of them is 14.10.2014).
- Two references to formulas in the docstrings of locked files are outdated and are left as they are, because the files are locked: in `chapter3/scripts/ana/ana.py` the deflated Sharpe ratio is formula (3.37) and the probability of backtest overfitting (3.38); in `chapter3/scripts/vol/volm.py` `mse_log` is the MSE of ln RV, whereas formula (3.28) gives the MSE of the variance.

### Reproducibility check

On 22.12.2026 the pipeline was run again from this repository in a clean Linux environment (Python 3.13, two CPU cores, no GPU) with the pinned library versions, and the outputs were compared with the files behind the printed tables.

| Part | What was recomputed | Result |
|---|---|---|
| Tables | 40 computed tables, 9 806 cells, rebuilt by `common/tables.py` from the recomputed outputs | no cell differs from the printed one |
| Chapter 1 | `10_stylized_facts.py`, `80_figs_1.py` | tables 1.2 and 1.4 and the numbers in the text are the same; the figures show the same content |
| Chapter 2: series, calibration, event catalogue | `01_data.py` – `06_tables.py` | byte-identical files; the numbers in the JSON files differ by at most 10⁻⁹ |
| Chapter 2: indicators | `32_compute.py`: 78 indicators and the control series in all 34 618 windows | largest relative difference 1.9·10⁻¹³ |
| Chapter 2: validation, sensitivity, reaction, groups | `40`, `41` (S1–S8), `50`, `63`, `66`, `67`, `70`–`73` | differences up to 1.1·10⁻¹⁶; also run from the recomputed indicators: three AUC values differ by at most 2·10⁻⁵ and five p-values by at most 2·10⁻⁴ (ties broken by rounding), no conclusion and no printed cell changes |
| Chapter 2: test within the bubble regime | `90_p4_regime.py` on 500 random days per market; `93_p4_run.py counts` and `main` | regime: within 10⁻¹⁵, the same flags; the test: identical files |
| Chapter 3: features, labels, folds | `20_features.py`, `21_ffd.py`, `30_labels.py`, `40_folds.py`, `uni/u10_labels.py` | features within 4·10⁻¹⁵; labels and folds byte-identical |
| Chapter 3: test-period analysis | `ana_u/a40`–`a47`, `53`–`56`, `80_figs_31.py`, from the stored forecasts | 45 files identical, the others within 10⁻⁸ |
| Chapter 3: training, sample | BTC-USD, triple barrier, h = 14, feature set T+E+C | logistic regression and k-NN: identical forecasts; ridge: within 7·10⁻⁶; the same configurations selected |

Not recomputed: the training of all models of Chapter 3 (more than 100 GPU hours), the download steps (`10_data.py`, `00_download.py`) and the simulations on synthetic data (`21*.py`, `92*.py`). Neural networks give the same forecasts only on the same hardware and library versions: GRU-FCN trained on a CPU gave forecasts whose correlation with the stored ones, computed on a GPU, is 0.92. The exact numbers of Chapter 3 for the networks therefore need the stored forecasts.

### Other changes made for publication

These files are not locked.

- **Absolute paths replaced with relative ones**: `chapter2/run_*.sh`, `chapter2/scripts/01_data.py` (the Brent vintage file is read from `data/`), `21b_protocol_size_extra.py`; `chapter3/scripts/common.py`, `10_data.py`, `check/labels_check.py`, `ana/ana.py`.
- **Code that produced reported results outside the pipeline scripts was added**: the figure scripts (`chapter2/scripts/80_figs_21.py`, `81_figs_22_23.py`, `82_figs_appendix_d.py`, `chapter3/scripts/80_figs_31.py`, `ana_u/a46_figs_3_2.py`, `ana_u/a47_figs_3_3.py`, style `common/figstyle.py`); `chapter2/scripts/72_ch23_windows.py` (numbers of subsection 2.3 that were computed by a figure script); `chapter3/scripts/ana_u/a45_parkinson.py` (table Е.7, computed in the analysis of protocol v2.0); `chapter3/scripts/54_net_params.py` (table 3.4); `40_folds.py` now also writes `folds/test_events_core.csv`. Each of them reproduces the published files (checked 05.12.2026): the figures of Chapters 2 and 3 pixel for pixel, the tables and numbers byte for byte, except a few values that differ in the last binary digit, as they do when the original code is run in the same environment. The Appendix Д figures were drawn from a copy of the indicator series rounded to eight significant digits; from the full-precision series used here at most 100 of about 5 million pixels per figure differ.
- **Removed or renamed**: `chapter2/scripts/32b_fix_specen.py` patched the stored SpecEn values after the fix of 0·ln 0 = 0; the fix is in `30_indicators.py`, so `32_compute.py` gives the corrected values directly. `21b_protocol_size_extra.py` no longer computes the removed residual level (it skips the corresponding random numbers, so its results are unchanged). `chapter3/scripts/check/p2_redundancy.py` and `b_1311_numbers.py` became `55_indicator_redundancy.py` and `56_ch3_text_numbers.py`.
- **Adapted to the reformatted code**: `chapter3/scripts/check/labels_check.py` takes the function definitions of `check/calibrate_labels.py` by cutting its text before the line `rows=[]`, which black rewrote as `rows = []`; the marker was changed accordingly, and `leak_check.py`, which cuts `20_features.py` the same way, now matches the marker only at the start of a line. Both checks give the same results as before.
- **Other added files**: `chapter2/scripts/00_download.py`; `chapter2/data/brent_eia_rbrte.csv`; `chapter3/scripts/check/calibrate_labels.py`, the label-calibration script of September 2026 that `labels_check.py` uses as an independent implementation; `verify_checksums.py`, this README, the licences and `CITATION.cff`.

## Hardware and run time

- **Chapter 2 and the data, labels and analysis of Chapter 3** ran on a cloud machine with 2 CPU cores and 7 GB RAM. All 78 indicators of one window take about 0.29 s for a 250-day window and 0.10 s for a 100-day window (34 618 windows in total); the full validation run takes about 1.5 h.
- **Training of the Chapter 3 models** ran on a PC with an AMD Ryzen 5 3600, 24 GB RAM and an NVIDIA GTX 1660 SUPER, under Windows.
  - Protocol v2.0: hybrid networks about 9–10 GPU hours, reference networks 4–5 h, classical models 2–2.5 h per asset for the main run and as much again for the ablation.
  - Protocol v3.0: planned at about 25 600 network trainings, estimated at 89 GPU hours, with the classical models in parallel in three CPU windows. The run finished on 29.10.2026, resumed several times from checkpoints.
- Seeds are fixed: 0 for the classical models, 0–2 for the networks. Network results can still differ slightly on other GPUs or library versions.

## Licence

Code: MIT (`LICENSE`). Protocols and documentation: CC BY 4.0 (`LICENSE-CC-BY-4.0.txt`). The data belong to their providers and are not covered by these licences; the included Brent series comes from the U.S. Energy Information Administration, whose data are in the public domain.

## Citation

Please cite the dissertation and the archived release of this repository (`CITATION.cff`; the Zenodo DOI will be added after the first release).

## Українською

Репозиторій містить код обчислювального комплексу дисертації А. О. Бєлінського «Моделювання фінансово-економічних процесів із застосуванням штучного інтелекту та теорії складних систем» (КНЕУ імені Вадима Гетьмана, 2026): від рядів цін до кожної розрахункової таблиці, рисунка і числа розділів 1–3 та додатків Г, Д і Е.

**Почніть з ноутбука `notebooks/00_start.ipynb`.** Одинадцять ноутбуків пояснюють українською кожен файл, показують потрібні функції, запускають скрипти і звіряють таблиці з надрукованими клітинка за клітинкою. Власного розрахункового коду ноутбуки не мають, тому код у них завжди той самий, яким отримано результати.

- Тека `chapter1` відповідає розділу 1: описова статистика і тести трьох ринків (табл. 1.2, 1.4) і рисунки розділу.
- Тека `chapter2` відповідає розділу 2: 78 індикаторів складності, каталог крахових і критичних подій, перевірка індикаторів-передвісників за зафіксованим протоколом, перевірка в межах режиму вибухового зростання, рисунки розділу 2 і додатка Д.
- Тека `chapter3` відповідає розділу 3: прогноз напряму тренду і реалізованої волатильності моделями машинного та глибинного навчання за протоколом v3.0 (для волатильності на горизонтах 5, 14 і 21 днів використано результати протоколу v2.0), аналіз тесту і рисунки розділу 3.
- Кожен скрипт починається із заголовка: яку частину дисертації він обслуговує (підрозділ, формули, таблиці, рисунки), що читає, що записує і як запускається. Відповідність результатів дисертації скриптам — у таблицях розділу «Where each result of the dissertation comes from».
- Лістинги В.1–В.10 додатка В містять ті самі оператори, що й файли, перелічені в таблиці вище (перевірено за синтаксичним деревом); у лістингах код набрано щільніше, а коментарі скорочено.

Код попередніх експериментів і функції, які остаточні розрахунки не викликають, вилучено, зокрема із зафіксованих файлів; код автоматично відформатовано (один оператор у рядку) і доповнено описами. Нові контрольні суми записано у файли фіксації окремою поправкою від 05.12.2026, попередні збережено. Старий і новий код на однакових даних дають однакові результати, а синтаксичне дерево кожного файла після форматування не змінилося.

Ряди цін до репозиторію не входять, крім ряду цін нафти марки Brent у версії EIA від 16.09.2026: пізніші версії джерела не містять 890 його дат. Джерела і скрипт завантаження решти рядів описано в `chapter2/data/README.md`. Ряди S&P 500 і BTC-USD завантажуються наново без змін, а з версією Brent з репозиторію скрипти 01–05 відтворюють ряди і каталог подій байт у байт.

Звірка контрольних сум — `python verify_checksums.py`. Ліцензії: код — MIT, тексти — CC BY 4.0.
