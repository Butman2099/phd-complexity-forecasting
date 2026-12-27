"""Спільні параметри і функції підготовки даних розділу 3 (10_data.py … 40_folds.py): шляхи, активи, горизонт міток 14,
межі частин першого розбиття, ваги дробового диференціювання.
"""

import numpy as np, pandas as pd
import os

U2 = (
    os.environ.get(
        "R2_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "chapter2"))
    )
    + os.sep
)  # корінь розділу 2 (ряди, індикатори, каталог подій)
ASSETS = ["SPX", "BTC", "BRENT"]
W_IND = {"SPX": 250, "BTC": 100, "BRENT": 250}  # вікно індикаторів складності
LABEL_START = {"SPX": "1990-01-02", "BTC": "2014-09-17", "BRENT": "1990-01-02"}
END = "2026-09-30"
H = 14  # горизонт міток
L_SEQ = 30  # довжина послідовності глибинних моделей
N_FOLDS = 5
FOLD_LEN = {"SPX": 250, "BTC": 183, "BRENT": 250}
TEST_SHARE = 0.25
TAU = 1e-4  # поріг ваг FFD
D_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
ENT = [
    'ApEn',
    'SampEn',
    'FuzzEn',
    'K2En',
    'CondEn',
    'PermEn',
    'DispEn',
    'SyDyEn',
    'BubbEn',
    'SlopEn',
    'IncrEn',
    'DistEn',
    'GridEn',
    'RangEn',
    'DivEn',
    'CoSiEn',
    'PhasEn',
    'AttnEn',
    'EnofEn',
    'SpecEn',
]
MF = [
    'dAlpha',
    'dF',
    'AlphaMax',
    'AlphaMin',
    'AlphaMean',
    'Alpha0',
    'dAlphaR',
    'dAlphaL',
    'Asym',
    'dS',
    'D1',
    'D2',
    'hFI',
    'AlphaCF',
    'Carea',
    'dDL',
    'dDR',
]
RQA = ['RR', 'DET', 'DIV', 'L', 'LEn', 'LAM', 'TT', 'VEn', 'WEn', 'Wavg', 'VDiv', 'WVDiv', 'DETRR', 'LAMDET', 'DiagRR']
NVG = [
    'AlgConn',
    'Energy',
    'SpecRad',
    'SpecGap',
    'SpecMom3',
    'NatConn',
    'GIC',
    'DegMax',
    'EigC',
    'CloseC',
    'InfoC',
    'BetwMax',
    'HarmC',
    'Assort',
    'AvgDegConn',
    'AvgClust',
    'Transit',
    'SqClust',
    'Density',
    'Diameter',
    'Radius',
    'LocEff',
    'GlobEff',
    'ApLen',
    'SmallW',
    'TSP',
]
C_ALL = ENT + MF + RQA + NVG
FAMILY = {**{c: "ENT" for c in ENT}, **{c: "MF" for c in MF}, **{c: "RQA" for c in RQA}, **{c: "NVG" for c in NVG}}
assert len(C_ALL) == 78


def ffd_weights(d, tau=TAU):
    """Ваги дробового диференціювання порядку d з порогом tau (ml4t-engineer); d = 0 — без перетворення."""
    from ml4t.engineer.features.fdiff import get_ffd_weights

    return np.array([1.0]) if d == 0 else get_ffd_weights(d, tau)


def ffd(x, d, tau=TAU):
    """FFD з фіксованим вікном: y_t = sum_{k<K} w_k x_{t-k}; перші K-1 значень — NaN (на відміну від ffdiff бібліотеки).
    Пропуски на початку ряду допускаються: перетворюється найдовший суцільний хвіст."""
    x = np.asarray(x, float)
    y = np.full_like(x, np.nan)
    if d == 0:
        return x.copy(), 1
    w = ffd_weights(d, tau)
    K = len(w)
    ok = ~np.isnan(x)
    if not ok.any():
        return y, K
    last_nan = np.where(~ok)[0]
    start = (last_nan[-1] + 1) if len(last_nan) and last_nan[-1] < len(x) - 1 else 0
    if np.isnan(x[start:]).any():
        raise ValueError("пропуски всередині ряду")
    seg = x[start:]
    if len(seg) >= K:
        y[start + K - 1 :] = np.convolve(seg, w, mode="valid")
    return y, K


def split_bounds(n_rows, a):
    """Позиційні межі: відкладений тест — останні 25 % рядків; 5 валідаційних відрізків підряд перед тестом.
    Повертає (test_start, [(v_start, v_end_excl), ...]) у позиціях рядків вибірки."""
    test_start = int(np.floor(n_rows * (1 - TEST_SHARE)))
    f = FOLD_LEN[a]
    folds = [(test_start - (N_FOLDS - i) * f, test_start - (N_FOLDS - i - 1) * f) for i in range(N_FOLDS)]
    return test_start, folds


def sample_dates(X, a):
    """Рядки вибірки: дата в періоді міток, усі ознаки визначені, є 14 майбутніх днів для мітки."""
    d = X.index[(X.index >= LABEL_START[a]) & (X.index <= END)]
    last_ok = X.index[X.index <= END][-H - 1]  # останній день, для якого відома ціна через 14 рядків
    d = d[d <= last_ok]
    ok = X.loc[d].notna().all(axis=1)
    first = ok[ok].index.min()
    return d[d >= first]
