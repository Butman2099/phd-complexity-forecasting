"""Протокол v3.0 — аналіз, крок 4: економічна оцінка обох задач, описово (підрозділи 3.2–3.3, табл. 3.13, 3.17, Е.3).

Напрям: стратегія «довга позиція, якщо p̂_t > 0,5, інакше поза ринком» (3.35), перерахунок щодня, дохідність t → t + 1,
витрати 5 / 10 / 5 б. п. на зміну позиції; перевірка — «довга / коротка» і витрати 0 та 2× (показники всіх моделей —
dir_metrics.csv, a41). Тут — зведення для найкращих за валідацією класичної, гібридної і еталонної моделей (T + E + C;
класичні й гібридні — також з T + E), правила моментуму і купівлі й утримання; DSR (3.37) і PBO (3.38).
Волатильність: цільове управління w_t = min(1, σ*/σ̂_t) (3.36; vol_ana.vol_target, σ* — медіана √RV^(h) навчальної
частини статичної моделі); стратегії — купівля й утримання, HAR, найкращі класична і гібридна з T + E і T + E + C;
VaR на h днів і тест Купіка (3.44) — допоміжно.
DSR: N — кількість конфігурацій, перевірених на валідаційних відрізках для «актив × горизонт (× розмітка)» (усі моделі,
набори і бази); V[SR] і PBO (CSCV, 16 блоків) — за матрицею денних дохідностей стратегії всіх конфігурацій класичних
моделей на 5 валідаційних відрізках.
Вихід: analysis/u3/econ_dir.csv, econ_vol.csv, dsr_dir.csv, dsr_vol.csv, pbo_dir.csv, pbo_vol.csv, var_vol.csv.
Запуск: python scripts/ana_u/a43_econ.py
"""

import os, sys, glob, json, numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from au import *
from ana import strat_returns
import vol_ana as VA

M = pd.read_csv(os.path.join(OUT, "dir_metrics.csv"))
NV = pd.read_csv(os.path.join(OUT, "dir_naive.csv"))
DV = pd.read_csv(os.path.join(OUT, "dir_val.csv"))
VS = pd.read_csv(os.path.join(OUT, "vol_val.csv")).fillna({"fs": ""})
PV = pd.read_parquet(os.path.join(OUT, "vol_pred.parquet"))
GV = {
    k: g.sort_values("row").reset_index(drop=True)
    for k, g in PV[PV.variant == "wf"].groupby(["asset", "h", "kind", "model", "fs"])
}
del PV
FOLDS = [f"fold{k}" for k in range(1, 6)]
PD = pd.read_parquet(
    os.path.join(OUT, "dir_pred.parquet"), filters=[("variant", "==", "wf"), ("kind", "in", ["ml", "hyb", "ref"])]
)
GD = {k: g.sort_values("row").p.values for k, g in PD.groupby(["asset", "h", "label", "kind", "model", "fs"])}
del PD
CLS = {"ml": "класична", "hyb": "гібридна", "ref": "еталонна"}


def sr_d(ret):
    """Денний коефіцієнт Шарпа."""
    s = ret.std(ddof=1)
    return float(ret.mean() / s) if s > 0 else 0.0


def dsr_of(ret, Vsr, N):
    """Дефльований коефіцієнт Шарпа (формула (3.37)) і порогове значення SR₀."""
    d_, sr0 = dsr(sr_d(ret), len(ret), float(stats.skew(ret)), float(stats.kurtosis(ret, fisher=False)), Vsr, N)
    return d_, sr0


# ================= напрям
E, D, PB = [], [], []
for a in AS:
    for h in HS:
        Pa = parts(a, h)
        for lab in LB:
            # ---- N і матриця валідаційних дохідностей класичних конфігурацій
            n_ml = sum(
                jload(f)["n_cfg"]
                for f in glob.glob(os.path.join(RU, "ml", "dir", a, f"{lab}_h{h}", "*", "*", "done.json"))
            )
            n_dl = 4 * len(glob.glob(os.path.join(RU, "dl", "dir", a, f"{lab}_h{h}", "*", "*", "best.json")))
            n_dl_abl = len([d for d in glob.glob(os.path.join(RU, "dl", "dir", a, f"{lab}_h{h}", "*", "*_fixTEC"))])
            N = n_ml + n_dl + n_dl_abl
            cols = []
            for f in sorted(glob.glob(os.path.join(RU, "ml", "dir", a, f"{lab}_h{h}", "*", "*", "val_all.parquet"))):
                v = pd.read_parquet(f, columns=["cfg", "part", "row", "p"])
                for c, g in v.groupby("cfg"):
                    out = []
                    for fo in FOLDS:
                        gg = g[g.part == fo].sort_values("row")
                        assert np.array_equal(gg.row.values, Pa[fo][1])
                        out.append(strat_returns(a, gg.row.values, gg.p.values)[0])
                    cols.append(np.concatenate(out))
            Mx = np.column_stack(cols)
            sr = Mx.mean(0) / np.maximum(Mx.std(0, ddof=1), 1e-12)
            Vsr = float(np.var(sr, ddof=1))
            pb, lam, negf = pbo_cscv(Mx, 16)
            PB.append(
                dict(
                    asset=a,
                    h=h,
                    label=lab,
                    N=N,
                    n_ml_cfg=n_ml,
                    n_dl_cfg=n_dl + n_dl_abl,
                    n_trials_matrix=Mx.shape[1],
                    T_val=Mx.shape[0],
                    var_sr=Vsr,
                    sd_sr_ann=float(np.sqrt(Vsr) * np.sqrt(PER[a])),
                    pbo=pb,
                    lam_median=lam,
                    share_neg_oos=negf,
                )
            )
            # ---- стратегії
            sel = [("купівля й утримання", None, None, None)]
            for kind, fss in (("ml", ("TE", "TEC")), ("hyb", ("TE", "TEC")), ("ref", ("TEC",))):
                v = DV[(DV.asset == a) & (DV.h == h) & (DV.label == lab) & (DV.kind == kind) & (DV.fs == "TEC")]
                bm = v.loc[v.val.idxmax(), "model"]
                for fs in fss:
                    sel.append((f"{CLS[kind]} {bm} {fs}", kind, bm, fs))
            rows = test_rows(a, h)
            for name, kind, m, fs in sel:
                if kind is None:
                    p = np.ones(len(rows))
                else:
                    p = GD[(a, h, lab, kind, m, fs)]
                for mode, cm in (("long", 1.0), ("long", 0.0), ("long", 2.0), ("short", 1.0)):
                    ret, pos = strat_returns(a, rows, p, mode, cm)
                    e = econ_metrics(a, ret, pos if mode == "long" else None)
                    E.append(
                        dict(
                            asset=a,
                            h=h,
                            label=lab,
                            strategy=name,
                            mode=mode,
                            cost_mult=cm,
                            ann_vol=float(ret.std(ddof=1) * np.sqrt(PER[a])),
                            **e,
                        )
                    )
                    if mode == "long" and cm == 1.0:
                        d_, sr0 = dsr_of(ret, Vsr, N)
                        D.append(
                            dict(
                                asset=a,
                                h=h,
                                label=lab,
                                strategy=name,
                                sharpe=e["sharpe"],
                                sr0_ann=sr0 * np.sqrt(PER[a]),
                                dsr=d_,
                                N=N,
                            )
                        )
        print("напрям", a, h, flush=True)
pd.DataFrame(E).to_csv(os.path.join(OUT, "econ_dir.csv"), index=False)
pd.DataFrame(D).to_csv(os.path.join(OUT, "dsr_dir.csv"), index=False)
pd.DataFrame(PB).to_csv(os.path.join(OUT, "pbo_dir.csv"), index=False)

# ================= волатильність
E, D, PB, VR = [], [], [], []


def vbest(a, h, kind):
    """Найкраща за валідацією модель класу (T + E + C) для прогнозу волатильності."""
    v = VS[(VS.asset == a) & (VS.h == h) & (VS.kind == kind) & (VS.fs == "TEC")]
    return v.loc[v.val.idxmin(), "model"]


def bh_ret(a, rows, cm):
    """Дохідність купівлі й утримання для стратегії цільового управління волатильністю (w = 1)."""
    r = VA.simple_ret1(a)[rows]
    ok = np.isfinite(r)
    w = np.ones(len(rows))
    ret = w * r - COST[a] * cm * np.abs(np.diff(np.r_[0.0, w]))
    return ret[ok], w[ok]


for a in AS:
    for h in HS:
        Pa = parts(a, h)
        tr_s, ev_s = Pa["test"]
        s_star = VA.sigma_star(a, h, tr_s)
        bm, bd = vbest(a, h, "ml"), vbest(a, h, "hyb")
        S = (
            [("купівля й утримання", None), ("HAR", GV[(a, h, "base", "HAR", "")])]
            + [(f"класична {bm} {fs}", GV[(a, h, "ml", bm, fs)]) for fs in ("TE", "TEC")]
            + [(f"гібридна {bd} {fs}", GV[(a, h, "hyb", bd, fs)]) for fs in ("TE", "TEC")]
        )
        rets = {}
        for cm in (1.0, 0.0, 2.0):
            for name, d in S:
                if d is None:
                    ret, w = bh_ret(a, ev_s, cm)
                else:
                    assert np.array_equal(d.row.values, ev_s)
                    ret, w = VA.vol_target(a, d.row.values, d.sig2.values, s_star, cm)
                e = VA.econ(a, ret, w)
                e["ann_vol"] = float(ret.std(ddof=1) * np.sqrt(PER[a]))
                E.append(dict(asset=a, h=h, cost_mult=cm, strategy=name, s_star=s_star, **e))
                if cm == 1.0:
                    rets[name] = ret
        # N і матриця валідаційних дохідностей класичних конфігурацій
        dirs = [vol_ml_dir(a, h, fs, m, fix) for fs in ("TE", "TEC") for m in ML_VOL for fix in (False,)] + [
            vol_ml_dir(a, h, fs, m, True) for fs in ABL for m in ML_VOL
        ]
        n_ml = sum(jload(os.path.join(d, "done.json"))["n_cfg"] for d in dirs)
        n_dl = 4 * (len(HYB) * 2 + len(REF)) + (len(ABL) if h == 14 else 0)
        N = n_ml + n_dl + len(BASES)
        cols = []
        for d in dirs:
            v = pd.read_parquet(os.path.join(d, "val_all.parquet"), columns=["cfg", "part", "row", "yhat", "s2"])
            for c, g in v.groupby("cfg"):
                out = []
                for fo in FOLDS:
                    gg = g[g.part == fo].sort_values("row")
                    assert np.array_equal(gg.row.values, Pa[fo][1])
                    out.append(
                        VA.vol_target(
                            a,
                            gg.row.values,
                            np.exp(gg.yhat.values + gg.s2.values / 2),
                            VA.sigma_star(a, h, Pa[fo][0]),
                            1.0,
                        )[0]
                    )
                cols.append(np.concatenate(out))
        Mx = np.column_stack(cols)
        sr = Mx.mean(0) / np.maximum(Mx.std(0, ddof=1), 1e-12)
        Vsr = float(np.var(sr, ddof=1))
        pb, lam, negf = pbo_cscv(Mx, 16)
        PB.append(
            dict(
                asset=a,
                h=h,
                N=N,
                n_ml_cfg=n_ml,
                n_dl_cfg=n_dl,
                n_base=len(BASES),
                n_trials_matrix=Mx.shape[1],
                T_val=Mx.shape[0],
                var_sr=Vsr,
                sd_sr_ann=float(np.sqrt(Vsr) * np.sqrt(PER[a])),
                pbo=pb,
                lam_median=lam,
                share_neg_oos=negf,
            )
        )
        for name, ret in rets.items():
            d_, sr0 = dsr_of(ret, Vsr, N)
            D.append(
                dict(
                    asset=a,
                    h=h,
                    strategy=name,
                    sharpe=sr_d(ret) * np.sqrt(PER[a]),
                    sr0_ann=sr0 * np.sqrt(PER[a]),
                    dsr=d_,
                    N=N,
                )
            )
        # VaR на h днів (допоміжно; вікна перекриваються — лише описово)
        r = T.returns(a)
        n = len(r)
        Rh = np.full(n, np.nan)
        cs = np.r_[0, np.cumsum(r)]
        idx = np.arange(n - h)
        Rh[idx] = cs[idx + 1 + h] - cs[idx + 1]
        for name, d in S[1:]:
            if not (name.endswith("TEC") or name == "HAR"):
                continue
            rr = d.row.values
            ok = np.isfinite(Rh[rr])
            for al in (0.01, 0.05):
                var_ = stats.norm.ppf(1 - al) * np.sqrt(d.sig2.values[ok] * h)
                x = int((Rh[rr][ok] < -var_).sum())
                nn = int(ok.sum())
                ph = x / nn
                lr = -2 * ((nn - x) * np.log(1 - al) + x * np.log(al)) + 2 * (
                    (nn - x) * np.log(max(1 - ph, 1e-300)) + (x * np.log(ph) if x else 0.0)
                )
                VR.append(
                    dict(
                        asset=a,
                        h=h,
                        strategy=name,
                        alpha=al,
                        n=nn,
                        exceed=x,
                        rate=ph,
                        kupiec_lr=lr,
                        kupiec_p=float(stats.chi2.sf(lr, 1)),
                    )
                )
        print("волатильність", a, h, "N =", N, "PBO", round(pb, 3), flush=True)
pd.DataFrame(E).to_csv(os.path.join(OUT, "econ_vol.csv"), index=False)
pd.DataFrame(D).to_csv(os.path.join(OUT, "dsr_vol.csv"), index=False)
pd.DataFrame(PB).to_csv(os.path.join(OUT, "pbo_vol.csv"), index=False)
pd.DataFrame(VR).to_csv(os.path.join(OUT, "var_vol.csv"), index=False)
print("готово")
