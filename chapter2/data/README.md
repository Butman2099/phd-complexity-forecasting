# Input data

One input file is included: `brent_eia_rbrte.csv`, the vintage of the EIA Brent series on which all Brent results of the dissertation are computed. It can no longer be downloaded in this form (see below); EIA data are in the public domain. The other price series are not part of this repository, because Yahoo Finance data may not be redistributed: `scripts/00_download.py` puts them in this folder (`chapter2/data/`). Chapter 3 reads the Chapter 2 series from here as well, and downloads its additional series itself (see below).

## Files read by `scripts/01_data.py`

| File | Source | Content | Used for |
|---|---|---|---|
| `raw_GSPC_yahoo.csv` | Yahoo Finance, symbol `^GSPC` | daily OHLC, 03.01.1950–30.09.2026, CSV as written by `yfinance` (three header lines) | S&P 500 close |
| `raw_BTC-USD_yahoo.csv` | Yahoo Finance, symbol `BTC-USD` | daily OHLC from 17.09.2014 | BTC-USD close from 17.09.2014 |
| `raw_BTC_coinmetrics.csv` | Coin Metrics Community API, metric `PriceUSD` | columns `date, close`, 18.07.2010–30.09.2026 | BTC-USD close before 17.09.2014; agreement check with Yahoo on the overlap |
| `brent_eia_rbrte.csv` (**included**) | U.S. Energy Information Administration, series RBRTE (Europe Brent Spot Price FOB), the vintage of 16.09.2026 | columns `date, close`, 20.05.1987–09.09.2026, 9 973 observations; SHA-256 `fdd10c0f3173ade635add05d2c0f474e5234d67c8a9749ce7cfd995ea1366b31` | Brent close up to 09.09.2026 |
| `raw_RBRTEd.xls` | EIA, <https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls> | the same series, later vintage | Brent close 10.09–30.09.2026; comparison of vintages |

The cut-off date is 30.09.2026. `scripts/00_download.py` downloads the other four files (`pip install yfinance xlrd`) and leaves the included `brent_eia_rbrte.csv` unchanged:

```
cd chapter2
python scripts/00_download.py
python scripts/01_data.py      # -> data/series_SPX.csv, series_BTC.csv, series_BRENT.csv, data/quality.json
```

## Reproducibility of the series (checked 04.12.2026)

- **S&P 500 and BTC-USD.** A fresh download with `00_download.py` reproduced the files used in the dissertation exactly: all dates and all open, high, low and close values for `^GSPC` and `BTC-USD`. The Coin Metrics prices differ by less than 4·10⁻¹² USD.
- **Brent.** The EIA vintage of 16.09.2026, on which all Brent results are computed, contains 890 trading days that the later EIA files (13.10.2026 and 04.12.2026) and the FRED copy of the series (DCOILBRENTEU, downloaded in October 2026) no longer contain (889 of them in 1987–2007 and 14.10.2014). On the 9 083 common days the prices are identical, and the EIA files of 13.10.2026 and 04.12.2026 agree on every day up to 30.09.2026. This is why the vintage of 16.09.2026 is included in the repository. A `brent_eia_rbrte.csv` built from a current download (`00_download.py` does this only if the file is absent) lacks those 890 days, and the Brent indicators, events and forecasts would differ from the dissertation. `01_data.py` reports the comparison of the two vintages in `data/quality.json` (`eia_vintages`).
- **End-to-end check (04.12.2026).** Files downloaded with `00_download.py` were combined with the included Brent vintage of 16.09.2026. On these inputs `01_data.py` produced `series_SPX.csv`, `series_BTC.csv` and `series_BRENT.csv`, and `03_calibrate.py`–`05_finalize.py` produced `events/catalog_all.csv` and `events/catalog_main_final.csv`. All five files have the SHA-256 checksums recorded in the lock files, so they are byte-identical to the files used in the dissertation. The calibration chose the same parameters: ε₀ = 2.5, T_min = 3, z_k = 2.75, z_c = 5.0, T_c = 45 days. The run used Python 3.13 with pandas 3.0 and took about 6 minutes on one core.
- The SHA-256 checksums of the series and of everything derived from them are recorded in the lock files (`chapter2/validation/p4/p4_lock.json`, `chapter3/protocol/protocol_lock_v3.json`). `python verify_checksums.py` in the repository root shows whether your regenerated files match.

## Other external data

- `scripts/31_check_labs.py` compares the indicator implementations with the code of the laboratory works of the textbook notebooks (<https://github.com/Butman2099/Complex-systems-book>, labs 3, 7 and 14). It expects the data of those labs in `indicators/lab3_DJI_1993_2022.csv` (DJIA, 1993–2022) and `indicators/lab7_DCOILWTICO.csv` (WTI, FRED series DCOILWTICO).
- Chapter 3 (`chapter3/scripts/10_data.py`) downloads `^GSPC`, `BTC-USD`, `^VIX`, `DX-Y.NYB`, `^TNX` and `^IRX` from Yahoo Finance through `ml4t-data`, up to 30.09.2026. It takes the close prices of the three assets from the Chapter 2 series in this folder.
