"""Протокол v3.0 — аналіз, крок 2: прогноз напряму (підрозділ 3.2, табл. 3.10–3.12, Е.1–Е.3, Е.8, Е.10).

Основний варіант — щорічне перенавчання (wf). Метрики всіх прогнозів (дні з мітками ±1; економіка — усі дні тесту),
наївні правила; H6 — ΔAUC T + E + C − T + E (3.39), тест DM на log-loss, поправка БХ у межах класу (класичні 315,
гібридні 180), чутливість — DM з лагом 2h і HLN; H7 — кризові вікна і верхній терціль волатильності (3.42); H8 — абляція
груп (3.41; класичні — Холм за 4 групами, правило «≥ 4 з 7»; гібридні — найкраща мережа «актив × розмітка», h = 14,
описово); H9 — найкраща гібридна проти найкращої класичної та еталонної (3.40), ранги 16 моделей на 45 наборах, критерії
Фрідмана і Немені (3.33), MCS за log-loss; H10 — метод розмітки (Вілкоксон, Холм за 3 парами); H11 — перенавчання проти
статичної моделі; H13 — критерій Пейджа за горизонтами (3.34). Поправки Холма для H11 і H13 — у a44.
Бутстреп: 2 000 повторень, середній блок max(20, h), ті самі індекси для всіх моделей «актив × горизонт» (зерно 0).
Правило висновку H6 і H8 — узгоджене: покращення — ΔAUC > 0 і DM < 0 (менша log-loss) з q < 0,05, погіршення —
ΔAUC < 0 і DM > 0; стовпці *_literal (без умови на знак DM) — допоміжні.
Вхід: analysis/u3/dir_pred.parquet, dir_val.csv (a40). Вихід: analysis/u3/dir_*.csv.
Запуск: python scripts/ana_u/a41_dir.py
"""

import os, sys, json, numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from au import *
from ana import strat_returns, prices

P = pd.read_parquet(os.path.join(OUT, "dir_pred.parquet"))
DV = pd.read_csv(os.path.join(OUT, "dir_val.csv"))
G = {
    k: (g.row.values, g.y.values.astype(float), g.p.values)
    for k, g in P.groupby(["asset", "h", "label", "kind", "model", "fs", "variant"], sort=False)
}
del P


def S(a, h, lab, kind, m, fs, v="wf"):
    """Прогноз (row, y, p) моделі з таблиці dir_pred."""
    return G[(a, h, lab, kind, m, fs, v)]


KIND = {**{m: "ml" for m in ML_DIR}, **{m: "hyb" for m in HYB}, **{m: "ref" for m in REF}}


def best(a, h, lab, kind):
    """Найкраща за валідацією модель класу (T + E + C) для «актив × горизонт × розмітка»."""
    v = DV[(DV.asset == a) & (DV.h == h) & (DV.label == lab) & (DV.kind == kind) & (DV.fs == "TEC")]
    return v.loc[v.val.idxmax(), "model"]


def econ(a, r, p):
    """Економічні показники стратегії за прогнозом: основний варіант і перевірки (витрати 0 і 2×, «довга/коротка»)."""
    out = {}
    for mode, cm, tag in (("long", 1.0, ""), ("long", 0.0, "_c0"), ("long", 2.0, "_c2"), ("short", 1.0, "_ls")):
        ret, pos = strat_returns(a, r, p, mode, cm)
        e = econ_metrics(a, ret, pos if mode == "long" else None)
        for k in (
            ("ann_ret", "sharpe", "mdd", "in_mkt", "turnover", "sr_daily") if tag == "" else ("ann_ret", "sharpe")
        ):
            if k in e:
                out[k + tag] = e[k]
        if tag == "":
            out["ann_vol"] = float(ret.std(ddof=1) * np.sqrt(PER[a]))
            out["n_days"] = len(ret)
    return out


# ---------------- 1. метрики
M = []
for (a, h, lab, kind, m, fs, v), (r, y, p) in G.items():
    if kind.endswith("_abl"):
        M.append(
            dict(
                asset=a,
                h=h,
                label=lab,
                kind=kind,
                model=m,
                fs=fs,
                variant=v,
                auc=auc(y, p),
                logloss=float(ll_series(y, p).mean()),
            )
        )
        continue
    d = dict(asset=a, h=h, label=lab, kind=kind, model=m, fs=fs, variant=v)
    d.update(cls_metrics(y, p))
    d.update(econ(a, r, p))
    M.append(d)
M = pd.DataFrame(M).merge(
    DV[["asset", "h", "label", "kind", "model", "fs", "val", "n_folds"]],
    how="left",
    on=["asset", "h", "label", "kind", "model", "fs"],
)
M.to_csv(os.path.join(OUT, "dir_metrics.csv"), index=False)
print("метрики:", M.shape, flush=True)

# ---------------- 2. наївні правила і купівля-утримання
NV = []
for a in AS:
    for h in HS:
        rows = test_rows(a, h)
        tr = static_train(a, h)
        _, c, _ = prices(a)
        mom = np.full(len(c), np.nan)
        mom[h:] = c[h:] / c[:-h] - 1
        for lab in LB:
            ya = U.label_u(a, lab, h)
            y = ya[rows]
            ytr = ya[tr]
            ytr = ytr[lab_mask(ytr)]
            maj = 1.0 if (ytr == 1).mean() >= 0.5 else 0.0
            for name, score, prob in (
                ("більший клас", np.full(len(rows), maj), np.full(len(rows), maj)),
                (f"моментум {h} днів", mom[rows], (mom[rows] > 0).astype(float)),
                ("завжди +1", np.ones(len(rows)), np.ones(len(rows))),
            ):
                cm = cls_metrics(y, prob)
                cm["auc"] = auc(y, score) if np.nanstd(score) > 0 else 0.5
                if np.nanstd(prob) == 0:
                    cm["mcc"] = 0.0
                d = dict(asset=a, h=h, label=lab, rule=name, **cm)
                d.update(econ(a, rows, prob * 0.999 + 0.0005))
                NV.append(d)
        ret, pos = strat_returns(a, rows, np.ones(len(rows)))
        e = econ_metrics(a, ret, pos)
        NV.append(
            dict(
                asset=a,
                h=h,
                label="—",
                rule="купівля й утримання",
                ann_ret=e["ann_ret"],
                sharpe=e["sharpe"],
                mdd=e["mdd"],
                in_mkt=1.0,
                ann_vol=float(ret.std(ddof=1) * np.sqrt(PER[a])),
            )
        )
NV = pd.DataFrame(NV)
NV.to_csv(os.path.join(OUT, "dir_naive.csv"), index=False)

# ---------------- 3. H6
H6 = []
for cls, kind, models in (("класичні", "ml", ML_DIR), ("гібридні", "hyb", HYB)):
    for a in AS:
        for h in HS:
            for lab in LB:
                for m in models:
                    r1, y, p1 = S(a, h, lab, kind, m, "TEC")
                    r0, _, p0 = S(a, h, lab, kind, m, "TE")
                    c, _ = cmp_dir(a, h, y, p1, p0)
                    H6.append(dict(cls=cls, asset=a, h=h, label=lab, model=m, **c))
    print("H6", cls, flush=True)
H6 = pd.DataFrame(H6)
for cls in H6.cls.unique():
    k = H6.cls == cls
    for p, q in (("p_dm", "q_bh"), ("p_dm2h", "q_bh2h"), ("p_hln", "q_bh_hln"), ("p_boot", "q_bh_boot")):
        H6.loc[k, q] = bh(H6.loc[k, p].values)
H6["dm_agrees"] = np.sign(H6.d) == -np.sign(H6.dm)  # ΔAUC > 0 і менша log-loss (або навпаки)
H6.to_csv(os.path.join(OUT, "dir_h6.csv"), index=False)
H6s = []
for (cls, a, h, lab), g in H6.groupby(["cls", "asset", "h", "label"], sort=False):
    need = 4 if cls == "класичні" else 3
    b, w, c = rule_count(g, "q_bh", need, +1, agree=True)  # основне — узгоджене правило
    bl, wl, cl = rule_count(g, "q_bh", need, +1)  # буквальне — чутливість
    alt = {k: rule_count(g, q, need, +1, agree=True)[2] for k, q in (("dm2h", "q_bh2h"), ("hln", "q_bh_hln"))}
    H6s.append(
        dict(
            cls=cls,
            asset=a,
            h=h,
            label=lab,
            n_models=len(g),
            n_pos=int((g.d > 0).sum()),
            n_better_sig=b,
            n_worse_sig=w,
            conclusion=c,
            median_d=float(g.d.median()),
            conclusion_dm2h=alt["dm2h"],
            conclusion_hln=alt["hln"],
            n_better_sig_literal=bl,
            n_worse_sig_literal=wl,
            conclusion_literal=cl,
        )
    )
H6s = pd.DataFrame(H6s)
H6s.to_csv(os.path.join(OUT, "dir_h6_summary.csv"), index=False)

# ---------------- 4. H7
H7 = []
for cls, kind, models in (("класичні", "ml", ML_DIR), ("гібридні", "hyb", HYB)):
    for a in AS:
        for h in HS:
            rows = test_rows(a, h)
            masks = (("кризові вікна", crisis_mask(a, rows)), ("верхній терціль волатильності", hv_mask(a, h, rows)))
            for lab in LB:
                for m in models:
                    r, y, p1 = S(a, h, lab, kind, m, "TEC")
                    _, _, p0 = S(a, h, lab, kind, m, "TE")
                    for reg, msk in masks:
                        ci, bi = cmp_dir(a, h, y, p1, p0, mask=msk)
                        co, bo = cmp_dir(a, h, y, p1, p0, mask=~msk)
                        lo, hi, pp = (
                            boot_p(bi - bo)
                            if np.isfinite(ci["d"]) and np.isfinite(co["d"])
                            else (np.nan, np.nan, np.nan)
                        )
                        H7.append(
                            dict(
                                cls=cls,
                                asset=a,
                                h=h,
                                label=lab,
                                model=m,
                                regime=reg,
                                n_in=ci["n"],
                                n_out=co["n"],
                                d_in=ci["d"],
                                d_out=co["d"],
                                diff=ci["d"] - co["d"],
                                diff_lo=lo,
                                diff_hi=hi,
                                p_boot=pp,
                            )
                        )
    print("H7", cls, flush=True)
H7 = pd.DataFrame(H7)
H7.to_csv(os.path.join(OUT, "dir_h7.csv"), index=False)
H7s = (
    H7.groupby(["cls", "regime", "asset", "h"], sort=False)
    .apply(
        lambda g: pd.Series(
            dict(
                n_units=int(g["diff"].notna().sum()),
                n_diff_pos=int((g["diff"] > 0).sum()),
                n_diff_pos_ci=int((g.diff_lo > 0).sum()),
                n_diff_neg_ci=int((g.diff_hi < 0).sum()),
                median_d_in=g.d_in.median(),
                median_d_out=g.d_out.median(),
                median_n_in=g.n_in.median(),
            )
        ),
        include_groups=False,
    )
    .reset_index()
)
H7s.to_csv(os.path.join(OUT, "dir_h7_summary.csv"), index=False)

# ---------------- 5. H8
H8 = []
for a in AS:
    for h in HS:
        for lab in LB:
            for cls, m_list, kind_abl, kind_main in (("класичні", ML_DIR, "ml_abl", "ml"),) + (
                (
                    (
                        "гібридні",
                        [jload(os.path.join(RU, "dl", "dir", a, f"{lab}_h14", "ablation_choice.json"))["best_hybrid"]],
                        "hyb_abl",
                        "hyb",
                    ),
                )
                if h == 14
                else ()
            ):
                for m in m_list:
                    _, y, pte = S(a, h, lab, kind_abl, m, "TE")
                    _, _, ptec = S(a, h, lab, kind_main, m, "TEC")
                    for typ in ("додавання", "вилучення"):
                        rr = []
                        for g in FAM:
                            p1, p0 = (
                                (S(a, h, lab, kind_abl, m, f"TE+{g}")[2], pte)
                                if typ == "додавання"
                                else (ptec, S(a, h, lab, kind_abl, m, f"TEC-{g}")[2])
                            )
                            c, _ = cmp_dir(a, h, y, p1, p0)
                            rr.append(dict(cls=cls, asset=a, h=h, label=lab, model=m, type=typ, group=g, **c))
                        for r_, x in zip(rr, holm([r_["p_dm"] for r_ in rr])):
                            r_["p_holm"] = x
                        H8 += rr
    print("H8", a, flush=True)
H8 = pd.DataFrame(H8)
H8.to_csv(os.path.join(OUT, "dir_h8.csv"), index=False)
H8s = []
for (a, h, lab, typ, g), d in H8[H8.cls == "класичні"].groupby(["asset", "h", "label", "type", "group"], sort=False):
    b, w, c = rule_count(d, "p_holm", 4, +1, agree=True)
    cl = rule_count(d, "p_holm", 4, +1)[2]
    H8s.append(
        dict(
            asset=a,
            h=h,
            label=lab,
            type=typ,
            group=g,
            n_pos=int((d.d > 0).sum()),
            n_better_sig=b,
            n_worse_sig=w,
            median_d=float(d.d.median()),
            conclusion_literal={
                "приріст": "внесок є",
                "погіршення": "група погіршує",
                "не встановлено": "не встановлено",
            }[cl],
            conclusion={"приріст": "внесок є", "погіршення": "група погіршує", "не встановлено": "не встановлено"}[c],
        )
    )
H8s = pd.DataFrame(H8s)
H8s.to_csv(os.path.join(OUT, "dir_h8_summary.csv"), index=False)

# ---------------- 6. H9
H9 = []
for a in AS:
    for h in HS:
        for lab in LB:
            bm, bd, br = best(a, h, lab, "ml"), best(a, h, lab, "hyb"), best(a, h, lab, "ref")
            _, y, pm1 = S(a, h, lab, "ml", bm, "TEC")
            _, _, pm0 = S(a, h, lab, "ml", bm, "TE")
            _, _, pd1 = S(a, h, lab, "hyb", bd, "TEC")
            _, _, pd0 = S(a, h, lab, "hyb", bd, "TE")
            _, _, pr = S(a, h, lab, "ref", br, "TEC")
            cm, bsm = cmp_dir(a, h, y, pm1, pm0)
            cd, bsd = cmp_dir(a, h, y, pd1, pd0)
            lo, hi, pb = boot_p(bsd - bsm)
            lv, _ = cmp_dir(a, h, y, pd1, pm1)
            rf, _ = cmp_dir(a, h, y, pd1, pr)
            H9.append(
                dict(
                    asset=a,
                    h=h,
                    label=lab,
                    best_ml=bm,
                    best_hyb=bd,
                    best_ref=br,
                    d_ml=cm["d"],
                    d_dl=cd["d"],
                    dd=cd["d"] - cm["d"],
                    dd_lo=lo,
                    dd_hi=hi,
                    dd_p=pb,
                    auc_hyb=lv["m1"],
                    auc_ml=lv["m0"],
                    hyb_vs_ml=lv["d"],
                    hyb_vs_ml_lo=lv["ci_lo"],
                    hyb_vs_ml_hi=lv["ci_hi"],
                    hyb_vs_ml_pdm=lv["p_dm"],
                    auc_ref=rf["m0"],
                    hyb_vs_ref=rf["d"],
                    hyb_vs_ref_lo=rf["ci_lo"],
                    hyb_vs_ref_hi=rf["ci_hi"],
                    hyb_vs_ref_pdm=rf["p_dm"],
                )
            )
H9 = pd.DataFrame(H9)
H9.to_csv(os.path.join(OUT, "dir_h9_pairs.csv"), index=False)
M16 = ML_DIR + HYB + REF
A16 = pd.DataFrame(
    {m: [auc(*S(a, h, lab, KIND[m], m, "TEC")[1:]) for a in AS for h in HS for lab in LB] for m in M16},
    index=[f"{a} h{h} {lab}" for a in AS for h in HS for lab in LB],
)
A16.to_csv(os.path.join(OUT, "dir_h9_auc16.csv"))


def ranks(Q, ascending):
    """Середні ранги моделей, критерій Фрідмана і критична різниця Немені (формула (3.33))."""
    R = Q.rank(axis=1, ascending=ascending, method="average")
    k, n = Q.shape[1], Q.shape[0]
    fr = stats.friedmanchisquare(*[Q[c].values for c in Q.columns])
    qa = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    out = pd.DataFrame(dict(avg_rank=R.mean().sort_values()))
    out["friedman_chi2"] = fr.statistic
    out["friedman_p"] = fr.pvalue
    out["CD_nemenyi"] = qa * np.sqrt(k * (k + 1) / (6 * n))
    out["n_sets"] = n
    return out


ranks(A16, False).to_csv(os.path.join(OUT, "dir_h9_ranks.csv"))
for h in HS:
    ranks(A16[[f" h{h} " in i for i in A16.index]], False).to_csv(os.path.join(OUT, f"dir_h9_ranks_h{h}.csv"))
MC = []
for a in AS:
    for h in HS:
        for lab in LB:
            names, cols = [], []
            for m in M16:
                for fs in (("TE", "TEC") if m not in REF else ("TEC",)):
                    _, y, p = S(a, h, lab, KIND[m], m, fs)
                    names.append(f"{m}/{fs}")
                    cols.append(ll_series(y, p))
            mc = mcs(np.column_stack(cols), names, alpha=0.10, B=B_BOOT, mean_block=block_len(h), seed=0)
            mc["asset"] = a
            mc["h"] = h
            mc["label"] = lab
            mc["logloss"] = mc.model.map(dict(zip(names, [c.mean() for c in cols])))
            MC.append(mc)
MC = pd.concat(MC, ignore_index=True)
MC.to_csv(os.path.join(OUT, "dir_mcs.csv"), index=False)
print("H9", flush=True)

# ---------------- 7. H10
Mw = M[(M.variant == "wf") & M.kind.isin(["ml", "hyb"])]
H10 = []
for fs in ("TEC", "TE"):
    for cls, kind in (("класичні", "ml"), ("гібридні", "hyb")):
        X = Mw[(Mw.fs == fs) & (Mw.kind == kind)]
        for metric in ("auc", "ba", "mcc", "sharpe", "ann_ret"):
            Pv = X.pivot_table(index=["asset", "h", "model"], columns="label", values=metric)
            res = []
            for l1, l2 in (("FH", "TB"), ("FH", "TS"), ("TB", "TS")):
                d = (Pv[l1] - Pv[l2]).values
                w = stats.wilcoxon(Pv[l1], Pv[l2]) if np.any(d != 0) else None
                res.append(
                    dict(
                        fs=fs,
                        cls=cls,
                        metric=metric,
                        pair=f"{l1}−{l2}",
                        n=len(d),
                        median_diff=float(np.median(d)),
                        n_pos=int((d > 0).sum()),
                        W=float(w.statistic) if w else np.nan,
                        p=float(w.pvalue) if w else 1.0,
                        mean1=float(Pv[l1].mean()),
                        mean2=float(Pv[l2].mean()),
                    )
                )
            for r_, q in zip(res, holm([r_["p"] for r_ in res])):
                r_["p_holm"] = float(q)
            H10 += res
H10 = pd.DataFrame(H10)
H10.to_csv(os.path.join(OUT, "dir_h10.csv"), index=False)
BAL = []
for a in AS:
    for h in HS:
        rows = test_rows(a, h)
        for lab in LB:
            y = U.label_u(a, lab, h)[rows]
            f = np.isfinite(y)
            BAL.append(
                dict(
                    asset=a,
                    h=h,
                    label=lab,
                    n_test=len(y),
                    n_defined=int(f.sum()),
                    share_neutral=float((y[f] == 0).mean()),
                    n_labeled=int(lab_mask(y).sum()),
                    share_up=float((y[lab_mask(y)] == 1).mean()),
                )
            )
pd.DataFrame(BAL).to_csv(os.path.join(OUT, "dir_balance.csv"), index=False)

# ---------------- 8. H11 (одиниці; Холм по 4 — a44)
H11 = []
for cls, kind, models in (("класичні", "ml", ML_DIR), ("гібридні", "hyb", HYB)):
    for a in AS:
        for h in HS:
            for lab in LB:
                for fs in ("TE", "TEC"):
                    for m in models:
                        _, y, pw = S(a, h, lab, kind, m, fs, "wf")
                        _, _, ps = S(a, h, lab, kind, m, fs, "static")
                        H11.append(
                            dict(
                                cls=cls,
                                asset=a,
                                h=h,
                                label=lab,
                                fs=fs,
                                model=m,
                                auc_wf=auc(y, pw),
                                auc_static=auc(y, ps),
                                d=auc(y, pw) - auc(y, ps),
                            )
                        )
H11 = pd.DataFrame(H11)
H11.to_csv(os.path.join(OUT, "dir_h11.csv"), index=False)

# ---------------- 9. H13 (Пейдж; Холм по 4 — a44)
H13 = []
for cls in ("класичні", "гібридні"):
    X = H6[H6.cls == cls].pivot_table(index=["asset", "label", "model"], columns="h", values="d")[HS]
    pt = page_two_sided(X.values)
    H13.append(
        dict(
            task="напрям",
            cls=cls,
            **pt,
            **{f"median_h{h}": float(X[h].median()) for h in HS},
            **{f"n_gain_h{h}": int((H6s[(H6s.cls == cls) & (H6s.h == h)].conclusion == "приріст").sum()) for h in HS},
        )
    )
pd.DataFrame(H13).to_csv(os.path.join(OUT, "dir_h13.csv"), index=False)
print("готово", flush=True)
