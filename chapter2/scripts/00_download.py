"""Завантаження вихідних рядів розділу 2 (табл. 2.1) у формат, який читає 01_data.py.

У розрахунках дисертації файли data/raw_* завантажено вручну 16.09 і 13.10.2026 з тих самих джерел; скрипт додано для
відтворення.
Вихід:
  data/raw_GSPC_yahoo.csv      — Yahoo Finance ^GSPC, з 03.01.1950 (формат CSV бібліотеки yfinance: три рядки
                                 заголовка);
  data/raw_BTC-USD_yahoo.csv   — Yahoo Finance BTC-USD, з 17.09.2014;
  data/raw_BTC_coinmetrics.csv — Coin Metrics Community API, PriceUSD, 18.07.2010–30.09.2026 (date, close);
  data/raw_RBRTEd.xls          — U.S. EIA, Europe Brent Spot Price FOB (RBRTE), денні дані;
  data/brent_eia_rbrte.csv     — лише якщо файла ще немає: те саме RBRTE у форматі (date, close) до 09.09.2026.
Версія RBRTE, на якій виконано розрахунки (16.09.2026, 9 973 спостереження), входить до репозиторію
(data/brent_eia_rbrte.csv) і не перезаписується: вона містить 890 дат 1987–2014 рр., яких немає в пізніших версіях
EIA і FRED (див. data/README.md).
Запуск: python scripts/00_download.py [--force]   (потрібні yfinance, pandas, xlrd)
"""

import io, sys, urllib.request
from pathlib import Path
import pandas as pd

D = Path(__file__).resolve().parents[1] / 'data'
END = '2026-10-01'  # дата відсікання 30.09.2026 включно (у yfinance кінець не включається)
VINTAGE_END = '2026-09-09'  # останній день версії RBRTE від 16.09.2026
EIA_XLS = 'https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls'
CM_CSV = (
    'https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?assets=btc&metrics=PriceUSD'
    '&frequency=1d&start_time=2010-07-18&end_time=2026-09-30&page_size=10000&format=csv'
)
FORCE = '--force' in sys.argv


def fetch(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def need(name):
    p = D / name
    if p.exists() and not FORCE:
        print(f'{name}: вже є, пропущено (--force — завантажити наново)')
        return None
    return p


def yahoo(symbol, start, name):
    p = need(name)
    if p is None:
        return
    import yfinance as yf

    df = yf.download(symbol, start=start, end=END, auto_adjust=False, progress=False, multi_level_index=True)
    if df is None or df.empty:
        raise SystemExit(f'{symbol}: Yahoo Finance не повернув даних')
    df.to_csv(p)
    print(f'{name}: {len(df)} рядків, {df.index.min().date()} – {df.index.max().date()}')


def coinmetrics(name='raw_BTC_coinmetrics.csv'):
    p = need(name)
    if p is None:
        return
    x = pd.read_csv(io.BytesIO(fetch(CM_CSV)))
    out = pd.DataFrame({'date': pd.to_datetime(x['time']).dt.strftime('%Y-%m-%d'), 'close': x['PriceUSD']})
    out.to_csv(p, index=False)
    print(f'{name}: {len(out)} рядків, {out.date.iloc[0]} – {out.date.iloc[-1]}')


def eia(name='raw_RBRTEd.xls', csv_name='brent_eia_rbrte.csv'):
    p = need(name)
    if p is not None:
        p.write_bytes(fetch(EIA_XLS))
        print(f'{name}: {p.stat().st_size} байт')
    c = D / csv_name
    if c.exists():
        print(f'{csv_name}: вже є, не змінено')
        return
    x = pd.read_excel(D / name, sheet_name='Data 1', skiprows=2)
    x.columns = ['date', 'close']
    x = x.dropna().assign(date=lambda d: pd.to_datetime(d.date))
    x = x[x.date <= VINTAGE_END]
    x.assign(date=x.date.dt.strftime('%Y-%m-%d')).to_csv(c, index=False)
    print(f'{csv_name}: {len(x)} рядків з поточної версії EIA (у версії 16.09.2026 — 9 973; див. data/README.md)')


if __name__ == '__main__':
    D.mkdir(exist_ok=True)
    yahoo('^GSPC', '1950-01-01', 'raw_GSPC_yahoo.csv')
    yahoo('BTC-USD', '2014-09-17', 'raw_BTC-USD_yahoo.csv')
    coinmetrics()
    eia()
