"""Додаткові числа тексту розділу 3 (описові; прогнози тесту не використовуються, окрім таблиці приростів dir_h6.csv).

  1. Давність даних, на яких оцінено ваги мереж, відносно початку річного блоку тесту (підрозділи 3.2–3.3, обмеження
     порівняння класів моделей H9): навчальні рядки [0; s_b − 301), t ≥ L − 1, для напряму — лише мітки ±1; ваги — перші
     round(0,85 n) − (max(21, h) + L) прикладів (як у dlu.train_predict_cls, dlv.train_predict_reg,
     targets.inner_split);
     для класичних моделей — останній день навчальної частини s_b − 302.
  2. Частка днів тесту, у які рівнева ознака (рівень ціни, індексу долара, доходність облігацій, строковий спред)
     перевищує
     найбільше значення навчальної частини — для статичної моделі і річних блоків (підрозділ 3.1).
  3. Критерій Пейджа (3.34) для приросту H6 за горизонтами окремо для активів (описово, підрозділ 3.2): двобічне
     p = 2·min(p↑, p↓) за таблицею analysis/u3/dir_h6.csv (a41_dir.py), якщо вона є.
Вхід: labels/u3/{A}_labels_u.parquet, features/{A}_raw.parquet, analysis/u3/dir_h6.csv. Вихід — лише в консоль.
Запуск: python scripts/56_ch3_text_numbers.py
"""

import os, sys, numpy as np, pandas as pd
from scipy import stats

ROOT = os.environ.get("R3_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AS = ["SPX", "BTC", "BRENT"]
BLOCK = {"SPX": 252, "BRENT": 252, "BTC": 365}
L, GAP, HS = 30, 301, [5, 14, 21, 42, 63]


def blocks(n, ts, B):
    m = n - ts
    k = max(1, m // B)
    st = [ts + i * B for i in range(k)]
    if m - k * B >= B / 2:
        st.append(ts + k * B)
    return [(s, (st[i + 1] if i + 1 < len(st) else n)) for i, s in enumerate(st)]


rows = []
lev = []
for a in AS:
    Y = pd.read_parquet(os.path.join(ROOT, "labels", "u3", f"{a}_labels_u.parquet"))
    d = pd.to_datetime(Y["date"]).values
    n = len(Y)
    ts = int(np.floor(n * 0.8))
    bl = blocks(n, ts, BLOCK[a])
    for task in ("vol", "dir"):
        for h in HS:
            gap = max(21, h) + L
            for kind in ([None] if task == "vol" else ["FH", "TB", "TS"]):
                for b, (s, e) in enumerate(bl):
                    tr = np.arange(0, s - GAP)
                    tr = tr[tr >= L - 1]
                    if task == "dir":
                        y = Y[f"{kind}_{h}"].values.astype(float).copy()
                        y[n - h :] = np.nan
                        tr = tr[np.isfinite(y[tr]) & (y[tr] != 0)]
                    n_in = int(round(len(tr) * 0.85))
                    last = tr[: max(n_in - gap, 10)][-1]
                    rows.append(
                        dict(
                            asset=a,
                            task=task,
                            h=h,
                            label=kind or "",
                            block=b + 1,
                            block_start=str(d[s])[:10],
                            fit_end=str(d[last])[:10],
                            lag_rows=int(s - last),
                            lag_years=float((d[s] - d[last]) / np.timedelta64(1, "D")) / 365.25,
                            classic_lag_years=float((d[s] - d[s - GAP - 1]) / np.timedelta64(1, "D")) / 365.25,
                            n_inner=int(len(tr) - n_in),
                        )
                    )
    R = pd.read_parquet(os.path.join(ROOT, "features", f"{a}_raw.parquet"))
    R["date"] = pd.to_datetime(R["date"])
    R = R.set_index("date").sort_index().reindex(pd.to_datetime(Y["date"]))
    for c in ("logP", "dxy_log", "tnx", "term_spread"):
        x = R[c].values
        st_ = 100 * np.mean(x[ts:] > np.nanmax(x[: ts - GAP]))
        wf = 100 * sum(np.sum(x[s:e] > np.nanmax(x[: s - GAP])) for s, e in bl) / (n - ts)
        lev.append(dict(asset=a, feature=c, above_train_max_static=round(st_, 1), above_train_max_blocks=round(wf, 1)))
D = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(
    "1. Давність даних, на яких оцінено ваги мереж, відносно початку блоку тесту, років (усі задачі, горизонти, розмітки, блоки):"
)
print(
    D.groupby("asset")
    .agg(
        lag_min=("lag_years", "min"),
        lag_max=("lag_years", "max"),
        rows_min=("lag_rows", "min"),
        rows_max=("lag_rows", "max"),
        classic_min=("classic_lag_years", "min"),
        classic_max=("classic_lag_years", "max"),
        inner_min=("n_inner", "min"),
        inner_max=("n_inner", "max"),
    )
    .round(2)
)
print("\n2. Частка днів тесту, у які ознака перевищує найбільше значення навчальної частини, %:")
print(pd.DataFrame(lev).to_string(index=False))
f = os.path.join(ROOT, "analysis", "u3", "dir_h6.csv")
if os.path.exists(f):
    H6 = pd.read_csv(f)
    print("\n3. Критерій Пейджа для приросту H6 за горизонтами окремо для активів (двобічне p = 2·min(p↑, p↓)):")
    for cls in ("класичні", "гібридні"):
        X = H6[H6.cls == cls].pivot_table(index=["asset", "label", "model"], columns="h", values="d")[HS]
        for a in AS:
            M = X.loc[a].values
            M = M[np.isfinite(M).all(1)]
            up = stats.page_trend_test(M, method="auto").pvalue
            dn = stats.page_trend_test(M[:, ::-1], method="auto").pvalue
            print(
                f"  {cls:9s} {a:5s} блоків {len(M):2d}: p = {min(1, 2 * min(up, dn)):.4f} ({'зростає' if up < dn else 'спадає'}); медіани за горизонтами",
                [round(float(v), 3) for v in np.median(M, 0)],
            )
