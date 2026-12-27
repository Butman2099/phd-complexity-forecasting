"""Протокол v3.0 — аналіз, крок 3: прогноз реалізованої волатильності (підрозділ 3.3, табл. 3.14–3.16, Е.4–Е.6, Е.9,
                   Е.10).

Основний варіант — щорічне перенавчання. h = 5 / 14 / 21 — результати протоколу v2.0 (шість класичних моделей, мережі,
бази) і градієнтний бустинг протоколу v3.0; h = 42, 63 — протокол v3.0.
Метрики всіх прогнозів: QLIKE і MSE (3.28), регресія Мінсера–Зарновіца (3.29), частка пояснених втрат відносно HAR.
H6 — ΔQLIKE T + E + C − T + E, DM (3.30), БХ: класичні 105, гібридні 60, правило «≥ 4 з 7» / «≥ 3 з 4»; чутливість —
DM з лагом 2h і HLN (3.31); для h ≤ 21 додатково — сім'ї протоколу v2.0 (шість класичних, 54 / 36, «≥ 4 з 6»).
H7; H8 (класичні — Холм за 4 групами, «≥ 4 з 7»; гібридні — найкраща мережа активу, h = 14, описово); H9 (найкраща
гібридна проти найкращої класичної та еталонної, ранги 21 прогнозу на 15 наборах, MCS (3.32)); H11; H12 — моделі з T + E
проти HAR, HAR + VIX і GARCH (3.43), Холм за 11 у межах «актив × горизонт»; H13 — критерій Пейджа (Холм — у a44).
Вхід: analysis/u3/vol_pred.parquet, vol_val.csv (a40). Вихід: analysis/u3/vol_*.csv.
Запуск: python scripts/ana_u/a42_vol.py
"""

import os, sys, json, numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from au import *

P = pd.read_parquet(os.path.join(OUT, "vol_pred.parquet"))
VS = pd.read_csv(os.path.join(OUT, "vol_val.csv")).fillna({"fs": ""})
G = {
    k: tuple(g[c].values for c in VCOLS)
    for k, g in P.groupby(["asset", "h", "kind", "model", "fs", "variant"], sort=False)
}
del P


def S(a, h, kind, m, fs, v="wf"):
    """Прогноз (row, y, rv, yhat, sig2) з таблиці vol_pred."""
    return G[(a, h, kind, m, "" if kind == "base" else fs, v)]


KIND = {**{m: "ml" for m in ML_VOL}, **{m: "hyb" for m in HYB}, **{m: "ref" for m in REF}, **{m: "base" for m in BASES}}


def best(a, h, kind, models=None):
    """Найкраща за валідацією модель класу (T + E + C) для «актив × горизонт»."""
    v = VS[(VS.asset == a) & (VS.h == h) & (VS.kind == kind) & (VS.fs == "TEC")]
    if models:
        v = v[v.model.isin(models)]
    return v.loc[v.val.idxmin(), "model"]


# ---------------- 1. метрики
M = []
bad_mz = []
for (a, h, kind, m, fs, v), d in G.items():
    if kind.endswith("_abl"):
        continue
    r, y, rv, yh, s2 = d
    x = dict(
        asset=a,
        h=h,
        kind=kind,
        model=m,
        fs=fs,
        variant=v,
        qlike=V.qlike(rv, s2),
        mse_var=mse_var(rv, s2),
        mse_log=V.mse_log(y, yh),
        n=int(np.isfinite(rv).sum()),
    )
    for tag, t_, f_ in (("mz", rv, s2), ("mzlog", y, yh)):
        if np.nanstd(f_) <= 1e-9 * abs(np.nanmean(f_)):
            bad_mz.append(f"{a} h{h} {kind} {m} {fs} {v} {tag}")
            continue
        try:
            x.update({f"{tag}_{k}": w for k, w in V.mincer_zarnowitz(t_, f_, h - 1).items() if k != "n"})
        except np.linalg.LinAlgError:
            bad_mz.append(f"{a} h{h} {kind} {m} {fs} {v} {tag}")
    har = S(a, h, "base", "HAR", "", v)
    x["expl_vs_har"] = 1 - x["qlike"] / V.qlike(har[2], har[4])
    x["bias_log"] = float(np.nanmean(y - yh))
    M.append(x)
M = pd.DataFrame(M).merge(
    VS[["asset", "h", "kind", "model", "fs", "val"]], how="left", on=["asset", "h", "kind", "model", "fs"]
)
M.to_csv(os.path.join(OUT, "vol_metrics.csv"), index=False)
print("метрики:", M.shape, "МЗ не визначена:", bad_mz, flush=True)

# ---------------- 2. H6 (сім'ї v3.0 і v2.0)
H6 = []
for cls, kind, models in (("класичні", "ml", ML_VOL), ("гібридні", "hyb", HYB)):
    for a in AS:
        for h in HS:
            for m in models:
                c, _ = cmp_vol(h, S(a, h, kind, m, "TEC"), S(a, h, kind, m, "TE"))
                H6.append(dict(cls=cls, asset=a, h=h, model=m, **c))
H6 = pd.DataFrame(H6)


def fam(df, tag):
    """Поправка БХ у межах класу для p-значень DM (лаг h − 1, 2h і HLN)."""
    for cls in df.cls.unique():
        k = df.cls == cls
        for p, q in (("p_dm", "q_bh"), ("p_dm2h", "q_bh2h"), ("p_hln", "q_bh_hln")):
            df.loc[k, q + tag] = bh(df.loc[k, p].values)


fam(H6, "")
k2 = (H6.h <= 21) & H6.model.isin(ML_V2 + HYB)
V2 = H6[k2].copy()
fam(V2, "_v2")
H6 = H6.merge(
    V2[["cls", "asset", "h", "model", "q_bh_v2", "q_bh2h_v2", "q_bh_hln_v2"]],
    how="left",
    on=["cls", "asset", "h", "model"],
)
H6.to_csv(os.path.join(OUT, "vol_h6.csv"), index=False)
H6s = []
for (cls, a, h), g in H6.groupby(["cls", "asset", "h"], sort=False):
    need = 4 if cls == "класичні" else 3
    b, w, c = rule_count(g, "q_bh", need, -1)
    row = dict(
        cls=cls,
        asset=a,
        h=h,
        n_models=len(g),
        n_neg=int((g.d < 0).sum()),
        n_better_sig=b,
        n_worse_sig=w,
        conclusion=c,
        median_d=float(g.d.median()),
        conclusion_dm2h=rule_count(g, "q_bh2h", need, -1)[2],
        conclusion_hln=rule_count(g, "q_bh_hln", need, -1)[2],
    )
    if h <= 21:
        g2 = g[g.model.isin(ML_V2 + HYB)]
        b2, w2, c2 = rule_count(g2, "q_bh_v2", need, -1)
        row.update(conclusion_v2fam=c2, n_better_sig_v2fam=b2, n_worse_sig_v2fam=w2)
    H6s.append(row)
H6s = pd.DataFrame(H6s)
H6s.to_csv(os.path.join(OUT, "vol_h6_summary.csv"), index=False)

# ---------------- 3. H12 (проти HAR; додатково HAR + VIX, GARCH)
H12 = []
for base in ("HAR", "HARVIX", "GARCH"):
    for a in AS:
        for h in HS:
            rr = [
                dict(
                    base=base,
                    asset=a,
                    h=h,
                    cls=("класичні" if kind == "ml" else "гібридні"),
                    model=m,
                    **cmp_vol(h, S(a, h, kind, m, "TE"), S(a, h, "base", base, ""))[0],
                )
                for kind, ms in (("ml", ML_VOL), ("hyb", HYB))
                for m in ms
            ]
            for col, out in (("p_dm", "p_holm"), ("p_dm2h", "p_holm2h"), ("p_hln", "p_holm_hln")):
                for r_, x in zip(rr, holm([r_[col] for r_ in rr])):
                    r_[out] = x
            H12 += rr
H12 = pd.DataFrame(H12)
# сім'я v2.0 для h ≤ 21 (H10 v2.0: 6 класичних + 4 гібридні, Холм по 10 у межах «актив × горизонт»)
k2 = (H12.h <= 21) & H12.model.isin(ML_V2 + HYB)
H12.loc[k2, "p_holm_v2"] = (
    H12[k2].groupby(["base", "asset", "h"]).p_dm.transform(lambda s: pd.Series(holm(s.values), index=s.index))
)
H12.to_csv(os.path.join(OUT, "vol_h12.csv"), index=False)
H12s = []
for (base, a, h, cls), g in H12.groupby(["base", "asset", "h", "cls"], sort=False):
    need = 4 if cls == "класичні" else 3
    b, w, c = rule_count(g, "p_holm", need, -1)
    lab = {"приріст": "ML точніші", "погіршення": f"{base} точніший", "не встановлено": "не встановлено"}
    H12s.append(
        dict(
            base=base,
            asset=a,
            h=h,
            cls=cls,
            n_better_sig=b,
            n_worse_sig=w,
            n_neg=int((g.d < 0).sum()),
            median_d=float(g.d.median()),
            conclusion=lab[c],
            conclusion_dm2h=lab[rule_count(g, "p_holm2h", need, -1)[2]],
            conclusion_hln=lab[rule_count(g, "p_holm_hln", need, -1)[2]],
            conclusion_v2fam=(
                lab[rule_count(g[g.model.isin(ML_V2 + HYB)], "p_holm_v2", need, -1)[2]] if h <= 21 else None
            ),
        )
    )
H12s = pd.DataFrame(H12s)
H12s.to_csv(os.path.join(OUT, "vol_h12_summary.csv"), index=False)
print("H6, H12", flush=True)

# ---------------- 4. H11 (одиниці)
H11 = []
for cls, kind, models in (("класичні", "ml", ML_VOL), ("гібридні", "hyb", HYB)):
    for a in AS:
        for h in HS:
            for fs in ("TE", "TEC"):
                for m in models:
                    w_, s_ = S(a, h, kind, m, fs, "wf"), S(a, h, kind, m, fs, "static")
                    qw, qs = V.qlike(w_[2], w_[4]), V.qlike(s_[2], s_[4])
                    H11.append(dict(cls=cls, asset=a, h=h, fs=fs, model=m, q_wf=qw, q_static=qs, d=qw - qs))
H11 = pd.DataFrame(H11)
H11.to_csv(os.path.join(OUT, "vol_h11.csv"), index=False)

# ---------------- 5. H9
H9 = []
for a in AS:
    for h in HS:
        bm, bd, br = best(a, h, "ml"), best(a, h, "hyb"), best(a, h, "ref")
        mt, me, dt, de = (
            S(a, h, "ml", bm, "TEC"),
            S(a, h, "ml", bm, "TE"),
            S(a, h, "hyb", bd, "TEC"),
            S(a, h, "hyb", bd, "TE"),
        )
        cm, bsm = cmp_vol(h, mt, me)
        cd, bsd = cmp_vol(h, dt, de)
        lo, hi, pb = boot_p(bsd - bsm)
        lv, _ = cmp_vol(h, dt, mt)
        rf, _ = cmp_vol(h, dt, S(a, h, "ref", br, "TEC"))
        H9.append(
            dict(
                asset=a,
                h=h,
                best_ml=bm,
                best_hyb=bd,
                best_ref=br,
                d_ml=cm["d"],
                d_dl=cd["d"],
                dd=cd["d"] - cm["d"],
                dd_lo=lo,
                dd_hi=hi,
                dd_p=pb,
                q_hyb=lv["m1"],
                q_ml=lv["m0"],
                hyb_vs_ml=lv["d"],
                hyb_vs_ml_lo=lv["ci_lo"],
                hyb_vs_ml_hi=lv["ci_hi"],
                hyb_vs_ml_pdm=lv["p_dm"],
                q_ref=rf["m0"],
                hyb_vs_ref=rf["d"],
                hyb_vs_ref_lo=rf["ci_lo"],
                hyb_vs_ref_hi=rf["ci_hi"],
                hyb_vs_ref_pdm=rf["p_dm"],
            )
        )
H9 = pd.DataFrame(H9)
H9.to_csv(os.path.join(OUT, "vol_h9_pairs.csv"), index=False)
F21 = [(KIND[m], m, "TEC") for m in ML_VOL + HYB + REF] + [("base", b, "") for b in BASES]
Q21 = pd.DataFrame(
    {m: [V.qlike(S(a, h, k, m, fs)[2], S(a, h, k, m, fs)[4]) for a in AS for h in HS] for k, m, fs in F21},
    index=[f"{a} h{h}" for a in AS for h in HS],
)
Q21.to_csv(os.path.join(OUT, "vol_h9_qlike21.csv"))
R = Q21.rank(axis=1, method="average")
kk, nn = Q21.shape[1], Q21.shape[0]
fr = stats.friedmanchisquare(*[Q21[c].values for c in Q21.columns])
qa = stats.studentized_range.ppf(0.95, kk, np.inf) / np.sqrt(2)
Rk = pd.DataFrame(dict(avg_rank=R.mean().sort_values()))
Rk["friedman_chi2"] = fr.statistic
Rk["friedman_p"] = fr.pvalue
Rk["CD_nemenyi"] = qa * np.sqrt(kk * (kk + 1) / (6 * nn))
Rk["n_sets"] = nn
Rk.to_csv(os.path.join(OUT, "vol_h9_ranks.csv"))
MC = []
for a in AS:
    for h in HS:
        names, cols = [], []
        for m in ML_VOL + HYB + REF + BASES:
            for fs in (("TE", "TEC") if KIND[m] in ("ml", "hyb") else (("TEC",) if KIND[m] == "ref" else ("",))):
                names.append(m + (f"/{fs}" if fs else ""))
                cols.append(qloss(S(a, h, KIND[m], m, fs))[1])
        mc = mcs(np.column_stack(cols), names, alpha=0.10, B=B_BOOT, mean_block=block_len(h), seed=0)
        mc["asset"] = a
        mc["h"] = h
        mc["qlike"] = mc.model.map(dict(zip(names, [c.mean() for c in cols])))
        MC.append(mc)
MC = pd.concat(MC, ignore_index=True)
MC.to_csv(os.path.join(OUT, "vol_mcs.csv"), index=False)
print("H9", flush=True)

# ---------------- 6. H8
H8 = []
for a in AS:
    hb = jload(os.path.join(RES, "vol_dl", a, "h14", "ablation_choice.json"))["best_hybrid"]
    for h in HS:
        for cls, models, kind_abl, kind_main in (("класичні", ML_VOL, "ml_abl", "ml"),) + (
            (("гібридні", [hb], "hyb_abl", "hyb"),) if h == 14 else ()
        ):
            for m in models:
                te = S(a, h, kind_abl, m, "TE")
                tec = S(a, h, kind_main, m, "TEC")
                for typ in ("додавання", "вилучення"):
                    rr = []
                    for g in FAM:
                        d1, d0 = (
                            (S(a, h, kind_abl, m, f"TE+{g}"), te)
                            if typ == "додавання"
                            else (tec, S(a, h, kind_abl, m, f"TEC-{g}"))
                        )
                        rr.append(dict(cls=cls, asset=a, h=h, model=m, type=typ, group=g, **cmp_vol(h, d1, d0)[0]))
                    for r_, x in zip(rr, holm([r_["p_dm"] for r_ in rr])):
                        r_["p_holm"] = x
                    H8 += rr
H8 = pd.DataFrame(H8)
H8.to_csv(os.path.join(OUT, "vol_h8.csv"), index=False)
H8s = []
for (a, h, typ, g), d in H8[H8.cls == "класичні"].groupby(["asset", "h", "type", "group"], sort=False):
    b, w, c = rule_count(d, "p_holm", 4, -1)
    H8s.append(
        dict(
            asset=a,
            h=h,
            type=typ,
            group=g,
            n_neg=int((d.d < 0).sum()),
            n_better_sig=b,
            n_worse_sig=w,
            median_d=float(d.d.median()),
            conclusion={"приріст": "внесок є", "погіршення": "погіршення", "не встановлено": "не встановлено"}[c],
        )
    )
H8s = pd.DataFrame(H8s)
H8s.to_csv(os.path.join(OUT, "vol_h8_summary.csv"), index=False)
print("H8", flush=True)

# ---------------- 7. H7
H7 = []
for cls, kind, models in (("класичні", "ml", ML_VOL), ("гібридні", "hyb", HYB)):
    for a in AS:
        for h in HS:
            for m in models:
                d1, d0 = S(a, h, kind, m, "TEC"), S(a, h, kind, m, "TE")
                r = d1[0]
                for reg, msk in (
                    ("кризові вікна", crisis_mask(a, r)),
                    ("верхній терціль волатильності", hv_mask(a, h, r)),
                ):
                    r1, l1 = qloss(d1)
                    _, l0 = qloss(d0)
                    dd = l1 - l0
                    mi = msk[np.isfinite(d1[2])].astype(float)
                    I = bidx(len(dd), h)
                    Wd, Wm = dd[I], mi[I]
                    bi = (Wd * Wm).sum(1) / np.maximum(Wm.sum(1), 1)
                    bo = (Wd * (1 - Wm)).sum(1) / np.maximum((1 - Wm).sum(1), 1)
                    lo, hi, pp = boot_p(bi - bo)
                    din, dout = float(dd[mi > 0].mean()), float(dd[mi == 0].mean())
                    H7.append(
                        dict(
                            cls=cls,
                            asset=a,
                            h=h,
                            model=m,
                            regime=reg,
                            n_in=int(mi.sum()),
                            d_in=din,
                            d_out=dout,
                            diff=din - dout,
                            diff_lo=lo,
                            diff_hi=hi,
                            p_boot=pp,
                        )
                    )
H7 = pd.DataFrame(H7)
H7.to_csv(os.path.join(OUT, "vol_h7.csv"), index=False)
H7s = (
    H7.groupby(["cls", "regime", "asset", "h"], sort=False)
    .apply(
        lambda g: pd.Series(
            dict(
                n_units=len(g),
                n_diff_neg=int((g["diff"] < 0).sum()),
                n_diff_neg_ci=int((g.diff_hi < 0).sum()),
                n_diff_pos_ci=int((g.diff_lo > 0).sum()),
                median_d_in=g.d_in.median(),
                median_d_out=g.d_out.median(),
                n_in=g.n_in.iloc[0],
            )
        ),
        include_groups=False,
    )
    .reset_index()
)
H7s.to_csv(os.path.join(OUT, "vol_h7_summary.csv"), index=False)

# ---------------- 8. H13 (значення — покращення: −ΔQLIKE)
H13 = []
for cls in ("класичні", "гібридні"):
    X = -H6[H6.cls == cls].pivot_table(index=["asset", "model"], columns="h", values="d")[HS]
    H13.append(
        dict(
            task="волатильність",
            cls=cls,
            **page_two_sided(X.values),
            **{f"median_h{h}": float(X[h].median()) for h in HS},
            **{f"n_gain_h{h}": int((H6s[(H6s.cls == cls) & (H6s.h == h)].conclusion == "приріст").sum()) for h in HS},
        )
    )
pd.DataFrame(H13).to_csv(os.path.join(OUT, "vol_h13.csv"), index=False)
print("готово", flush=True)
