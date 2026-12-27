"""Числа тексту і таблиць підрозділу 3.1 (описові статистики, без вибору моделей; табл. 3.2, 3.3, 3.5, рис. 3.1).

Межі і обсяги частин схеми валідації за активами, головні події в тесті й на валідації, статистики ln RV за горизонтами
і частинами, мітки (калібрування, частки класів), кількість ознак за групами, кількість навчальних прикладів з мітками
±1. Кількість параметрів мереж (табл. 3.4) рахує 54_net_params.py.
Вхід: labels/u3, analysis/u3/dir_balance.csv (ana_u/a41_dir.py), features/feature_list.csv, folds/test_events.csv.
Вихід: analysis/u3/ch31_numbers.json.
Запуск: python scripts/53_ch31_numbers.py
"""

import os, sys, json, numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
R = os.environ.setdefault("R3_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(R, "scripts", p) for p in ("uni", "exp", "vol", "exp_d")]
import uni, targets as T
from wf import bounds, blocks

os.chdir(R)
A = ["SPX", "BTC", "BRENT"]
ANN = {"SPX": 252, "BTC": 365, "BRENT": 252}
out = {}
# --- розбиття
P = {}
for a in A:
    d = pd.to_datetime(T.dates(a))
    n, ts, folds = bounds(a)
    P[a] = dict(
        n=n,
        first=str(d[0].date()),
        last=str(d[-1].date()),
        test_start=str(d[ts].date()),
        test_n=n - ts,
        folds=[
            dict(
                start=str(d[v0].date()),
                end=str(d[v1 - 1].date()),
                n=v1 - v0,
                train_n=v0 - 301,
                train_end=str(d[v0 - 302].date()),
            )
            for v0, v1 in folds
        ],
        static_train_n=ts - 301,
        static_train_end=str(d[ts - 302].date()),
        blocks=[dict(start=str(d[s].date()), end=str(d[e - 1].date()), n=e - s, train_n=s - 301) for s, e in blocks(a)],
        fold5_eval={h: len(uni.parts_u(a, h, with_blocks=False, folds_only=True)[4][2]) for h in uni.HS_U},
        test_defined={h: int(n - ts - h) for h in uni.HS_U},
    )
out["parts"] = P
# --- події каталогу в тесті і на валідації
EV = pd.read_csv("folds/test_events.csv", parse_dates=["t0"])
ev = {}
for a in A:
    d = pd.to_datetime(T.dates(a))
    n, ts, folds = bounds(a)
    e = EV[EV.asset == a]
    ev[a] = dict(
        test=[(r.event_id, str(r.t0.date()), r.cls) for r in e.itertuples() if r.t0 >= d[ts]],
        val=[(r.event_id, str(r.t0.date()), r.cls) for r in e.itertuples() if d[folds[0][0]] <= r.t0 < d[ts]],
    )
out["events"] = ev
# --- ln RV за частинами
rv = []
for a in A:
    n, ts, folds = bounds(a)
    for h in uni.HS_U:
        y, r = T.target(a, h)
        idx = dict(train=np.arange(0, ts - 301), val=np.arange(folds[0][0], ts - max(21, h)), test=np.arange(ts, n))
        row = dict(asset=a, h=h)
        for k, ii in idx.items():
            yy = y[ii]
            m = np.isfinite(yy)
            rr = r[ii][m]
            row[f"vol_{k}"] = float(np.sqrt(np.mean(rr) * ANN[a]) * 100)
            row[f"sd_{k}"] = float(np.std(yy[m]))
            row[f"mean_{k}"] = float(np.mean(yy[m]))
            row[f"n_{k}"] = int(m.sum())
        ytr = pd.Series(y[: ts - 301])
        row["ac_h_train"] = float(ytr.autocorr(h))
        row["ac1_train"] = float(ytr.autocorr(1))
        rv.append(row)
out["lnrv"] = rv
# --- мітки: тест і валідація
LS = pd.read_csv("labels/u3/label_stats_u.csv")
BAL = pd.read_csv("analysis/u3/dir_balance.csv")
CAL = pd.read_csv("labels/u3/calibration_u.csv")
out["labels"] = dict(cal=CAL.to_dict("records"), stats=LS.to_dict("records"), test=BAL.to_dict("records"))
# --- ознаки
F = pd.read_csv("features/feature_list.csv")
out["features"] = {
    a: dict(
        T=int(((F.asset == a) & (F.group == "T")).sum()),
        E=int(((F.asset == a) & (F.group == "E")).sum()),
        C=int(((F.asset == a) & (F.group == "C")).sum()),
        Wmax=int(F[F.asset == a].W.max()),
        Wmax_feat=F[F.asset == a].sort_values("W").iloc[-1].feature,
    )
    for a in A
}
# --- навчальні приклади з мітками ±1 (статична модель і останній блок), h = 14
ex = {}
for a in A:
    n, ts, folds = bounds(a)
    bl = blocks(a)
    for kind in ("FH", "TB", "TS"):
        for h in (5, 14, 63):
            y = uni.label_u(a, kind, h)

            def cnt(e):
                yy = y[:e]
                return int((np.isfinite(yy) & (yy != 0)).sum())

            ex[f"{a}_{kind}_{h}"] = dict(
                fold1=cnt(folds[0][0] - 301), static=cnt(ts - 301), last_block=cnt(bl[-1][0] - 301)
            )
out["train_examples"] = ex
json.dump(out, open("analysis/u3/ch31_numbers.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out["parts"], ensure_ascii=False)[:3000])
print(ev)
print(pd.DataFrame(rv).round(3).to_string())
print(json.dumps(ex, ensure_ascii=False))
print(out["features"])
