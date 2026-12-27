"""Файли розбиття folds/{A}_folds.json і список подій тесту folds/test_events.csv (зчитують і фіксують протоколи v2.0 і
v3.0).

Межі частин остаточної схеми валідації задає exp_d/wf.py; тут — розбиття покрокової валідації з розширюваним вікном
(WalkForwardCV, позиційні індекси, відлік назад від тесту) з буфером max_j D_j + L − 1 і очищенням за горизонтом 14,
власна перевірка меж і головні події каталогу розділу 2, що потрапляють у валідацію і тест.
Вихід: folds/{A}_folds.json, folds/folds_summary.csv, folds/test_events.csv, folds/test_events_core.csv.
Запуск: python scripts/40_folds.py
"""

import sys, json, numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts")
from common import *
from ml4t.diagnostic.splitters import WalkForwardCV

rows, ev_rows = [], []
cat = pd.read_csv(U2 + "events/catalog_main_final.csv", parse_dates=["t0", "t1", "peak", "trough"])
for a in ASSETS:
    info = json.load(open(f"features/sample_{a}.json"))
    gap = int(info["gap"])
    X = pd.read_parquet(f"features/{a}_X.parquet")
    dates = pd.DatetimeIndex(X["date"])
    n = len(dates)
    lab = pd.read_parquet(f"labels/{a}_labels.parquet")
    ts, bounds = split_bounds(n, a)
    cv = WalkForwardCV(
        n_splits=N_FOLDS,
        test_size=FOLD_LEN[a],
        gap=gap,
        label_horizon=H,
        expanding=True,
        consecutive=True,
        test_period=n - ts,
        fold_direction="backward",
    )
    folds = []
    for i, (tr, va) in enumerate(cv.split(np.zeros((n, 1)))):
        # власна перевірка: суцільність, межі, буфер, відсутність перетину міток
        assert tr.min() == 0 and tr.max() - tr.min() + 1 == len(tr) and va.max() - va.min() + 1 == len(va)
        assert (va.min(), va.max() + 1) == bounds[i], (a, i, va.min(), bounds[i])
        assert va.min() - tr.max() - 1 == gap and tr.max() + H < va.min()
        folds.append(
            dict(
                fold=i + 1,
                train=[0, int(tr.max()) + 1],
                val=[int(va.min()), int(va.max()) + 1],
                train_dates=[str(dates[0].date()), str(dates[tr.max()].date())],
                val_dates=[str(dates[va.min()].date()), str(dates[va.max()].date())],
            )
        )
    ti = cv.test_indices_
    assert ti.min() == ts and ti.max() == n - 1
    final = dict(
        train=[0, ts - gap],
        test=[ts, n],
        train_dates=[str(dates[0].date()), str(dates[ts - gap - 1].date())],
        test_dates=[str(dates[ts].date()), str(dates[-1].date())],
    )
    json.dump(
        dict(
            asset=a,
            n=n,
            gap=gap,
            label_horizon=H,
            L=L_SEQ,
            D_max=info["D_max"],
            D_max_feature=info["D_max_feature"],
            folds=folds,
            final=final,
        ),
        open(f"folds/{a}_folds.json", "w"),
        ensure_ascii=False,
        indent=1,
    )
    for f in folds + [
        dict(
            fold="тест",
            train=final["train"],
            val=final["test"],
            train_dates=final["train_dates"],
            val_dates=final["test_dates"],
        )
    ]:
        r = dict(
            asset=a,
            fold=f["fold"],
            train_from=f["train_dates"][0],
            train_to=f["train_dates"][1],
            n_train=f["train"][1] - f["train"][0],
            val_from=f["val_dates"][0],
            val_to=f["val_dates"][1],
            n_val=f["val"][1] - f["val"][0],
            gap=gap,
        )
        for m in ("FH_14_25", "TB_14_25", "TS_14_25"):
            v = lab[m].values
            r[f"kept_train_{m[:2]}"] = int((v[f["train"][0] : f["train"][1]] != 0).sum())
            r[f"kept_val_{m[:2]}"] = int((v[f["val"][0] : f["val"][1]] != 0).sum())
        rows.append(r)
    # події каталогу у валідаційних відрізках і в тесті
    c = cat[(cat.asset == a) & (cat.main == True)]
    for _, e in c.iterrows():
        part = (
            "тест"
            if e.t0 >= dates[ts]
            else (
                "валідація" if e.t0 >= dates[bounds[0][0]] else ("буфер/навчання" if e.t0 >= dates[0] else "до вибірки")
            )
        )
        ev_rows.append(
            dict(
                asset=a,
                event_id=e.event_id,
                t0=str(e.t0.date()),
                cls=e.cls,
                origin=e.origin,
                drop_pct=round(e.drop_pct, 1),
                part=part,
            )
        )
    print(
        a,
        "n",
        n,
        "gap",
        gap,
        "| розбиття:",
        [(f["val_dates"][0], f["train"][1]) for f in folds],
        "| тест з",
        final["test_dates"][0],
        "остаточне навчання",
        final["train"][1],
    )
S = pd.DataFrame(rows)
S.to_csv("folds/folds_summary.csv", index=False)
E = pd.DataFrame(ev_rows)
E.to_csv("folds/test_events.csv", index=False)
# головні події тесту з датами піку, ядра й дна — для кризових вікон аналізу (ana.crisis_windows)
core = cat.set_index("event_id").loc[E[E.part == "тест"].event_id].reset_index()
core["drop_pct"] = core.drop_pct.round(1)
core[["asset", "event_id", "peak", "t0", "t1", "trough", "cls", "origin", "drop_pct", "bubble"]].to_csv(
    "folds/test_events_core.csv", index=False
)
print(E.groupby(["asset", "part"]).size().unstack(fill_value=0))
