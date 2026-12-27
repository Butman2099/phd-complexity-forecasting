"""Протокол v3.0 — аналіз, крок 1: збирання прогнозів тесту і валідаційних оцінок обох задач, перевірки повноти й
                   режиму.

Волатильність h = 5 / 14 / 21: шість класичних моделей, мережі і бази — результати протоколу v2.0 (results/vol_*;
режим «фіксація 2026-10-24T04:54:46»); градієнтний бустинг і все для h = 42, 63 — протокол v3.0 (results/u3).
Вихід (analysis/u3):
  dir_pred.parquet — напрям: asset, h, label, kind (ml / hyb / ref / ml_abl / hyb_abl), model, fs, variant (wf /
                     static), row, y, p;
  dir_val.csv      — критерій вибору (середня ROC-AUC відрізків обраної конфігурації), кількість конфігурацій і
                     відрізків;
  dir_seeds.csv    — ROC-AUC окремих зерен мереж (wf) і середня кореляція прогнозів зерен;
  vol_pred.parquet — волатильність: asset, h, kind (base / ml / hyb / ref / ml_abl / hyb_abl), model, fs, variant, row,
                     y, rv, yhat, sig2;
  vol_val.csv      — валідаційна QLIKE обраної конфігурації (бази — середня QLIKE відрізків);
  load_checks.json — режими за джерелами, кількості, збіг міток з labels/u3, нечислові або недодатні прогнози.
Запуск: python scripts/ana_u/a40_load.py
"""

import os, sys, json, numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from au import *

REG2 = "фіксація 2026-10-24T04:54:46"
chk = dict(
    regime_v3=REG3, regimes={}, n_series={}, label_mismatch=[], nonfinite=[], abl_cfg_mismatch=[], folds_used_short=[]
)


def seen(src, r):
    """Запис режиму розрахунку (фіксація протоколу) для джерела прогнозів."""
    chk["regimes"].setdefault(src, set()).update(r if isinstance(r, (set, list)) else {r})


# ================= напрям
rows, vals, seeds = [], [], []


def add_d(a, h, lab, kind, model, fs, variant, r, y, p):
    """Додає прогноз напряму до таблиці dir_pred і рахує нечислові прогнози."""
    bad = int((~np.isfinite(p))[lab_mask(y)].sum())
    if bad:
        chk["nonfinite"].append(f"dir {a} h{h} {lab} {kind} {model} {fs} {variant}: {bad}")
    rows.append(
        pd.DataFrame(
            dict(
                asset=a,
                h=np.int16(h),
                label=lab,
                kind=kind,
                model=model,
                fs=fs,
                variant=variant,
                row=np.asarray(r, np.int32),
                y=np.asarray(y, np.float32),
                p=np.asarray(p, np.float64),
            )
        )
    )
    chk["n_series"][f"dir_{kind}"] = chk["n_series"].get(f"dir_{kind}", 0) + 1


for a in AS:
    for h in HS:
        for lab in LB:
            ytrue = U.label_u(a, lab, h)[test_rows(a, h)]

            def ycheck(y, tag):
                if not np.array_equal(np.isnan(y), np.isnan(ytrue)) or not np.array_equal(
                    y[~np.isnan(y)], ytrue[~np.isnan(ytrue)]
                ):
                    chk["label_mismatch"].append(tag)

            for fs in ("TE", "TEC"):
                for m in ML_DIR:
                    j = jload(os.path.join(dir_ml_dir(a, h, lab, fs, m), "done.json"))
                    seen("u3 ml dir", j["regime"])
                    assert not j["folds_only"] and j["h"] == h and j["label"] == lab
                    for v in ("wf", "static"):
                        r, y, p = dir_ml(a, h, lab, fs, m, v)
                        ycheck(y, f"{a} {h} {lab} {fs} {m} {v}")
                        add_d(a, h, lab, "ml", m, fs, v, r, y, p)
                    vals.append(
                        dict(
                            asset=a,
                            h=h,
                            label=lab,
                            kind="ml",
                            model=m,
                            fs=fs,
                            val=j["val_crit_mean"],
                            best_cfg_id=j["best_cfg_id"],
                            n_cfg=j["n_cfg"],
                            n_folds=len(j["folds_used"]),
                        )
                    )
                    if len(j["folds_used"]) < 5:
                        chk["folds_used_short"].append(f"{a} h{h} {lab} {fs} {m}: {','.join(j['folds_used'])}")
                for arch in HYB + (REF if fs == "TEC" else []):
                    kind = "hyb" if arch in HYB else "ref"
                    c, bj = dl_best("dir", a, h, lab, fs, arch)
                    seen("u3 dl dir", bj["regime"])
                    assert (
                        bj["max_epochs"] == 100 and len(bj["mean_val"]) == 4 and np.isfinite(bj["mean_val"]).all()
                    ), f"{a} {h} {lab} {fs} {arch}: неповна сітка"
                    for v in ("wf", "static"):
                        r, y, p, ps, _, rg = dir_dl(a, h, lab, fs, arch, v)
                        seen("u3 dl dir", rg)
                        ycheck(y, f"{a} {h} {lab} {fs} {arch} {v}")
                        add_d(a, h, lab, kind, arch, fs, v, r, y, p)
                        if v == "wf":
                            sa = [auc(y, q) for q in ps]
                            seeds.append(
                                dict(
                                    asset=a,
                                    h=h,
                                    label=lab,
                                    kind=kind,
                                    model=arch,
                                    fs=fs,
                                    auc_s0=sa[0],
                                    auc_s1=sa[1],
                                    auc_s2=sa[2],
                                    auc_ens=auc(y, p),
                                    seed_corr=float(
                                        np.mean([np.corrcoef(ps[i], ps[k])[0, 1] for i, k in ((0, 1), (0, 2), (1, 2))])
                                    ),
                                )
                            )
                    vals.append(
                        dict(
                            asset=a,
                            h=h,
                            label=lab,
                            kind=kind,
                            model=arch,
                            fs=fs,
                            val=float(bj["mean_val"][c]),
                            best_cfg_id=c,
                            n_cfg=4,
                            n_folds=len(bj["folds_used"]),
                        )
                    )
            # абляція класичних (конфігурація T + E + C без пошуку; wf)
            for fs in ABL:
                for m in ML_DIR:
                    j = jload(os.path.join(dir_ml_dir(a, h, lab, fs, m, True), "done.json"))
                    src = jload(os.path.join(dir_ml_dir(a, h, lab, "TEC", m), "done.json"))
                    seen("u3 ml dir", j["regime"])
                    if not (
                        j["fixed_cfg_from"] == "TEC"
                        and j["fixed_src_cfg_id"] == src["best_cfg_id"]
                        and j["best_cfg"] == src["best_cfg"]
                    ):
                        chk["abl_cfg_mismatch"].append(f"dir {a} {h} {lab} {fs} {m}")
                    r, y, p = dir_ml(a, h, lab, fs, m, "wf", True)
                    add_d(a, h, lab, "ml_abl", m, fs, "wf", r, y, p)
        # абляція найкращої гібридної (h = 14)
        if h == 14:
            for lab in LB:
                ch = jload(os.path.join(RU, "dl", "dir", a, f"{lab}_h14", "ablation_choice.json"))
                c, _ = dl_best("dir", a, 14, lab, "TEC", ch["best_hybrid"])
                assert c == ch["cfg"]
                for fs in ABL:
                    r, y, p, ps, _, rg = dir_dl(a, 14, lab, fs, ch["best_hybrid"], "wf", cfg=ch["cfg"], fix=True)
                    seen("u3 dl dir", rg)
                    add_d(a, 14, lab, "hyb_abl", ch["best_hybrid"], fs, "wf", r, y, p)
    print("напрям", a, flush=True)
D = pd.concat(rows, ignore_index=True)
D.to_parquet(os.path.join(OUT, "dir_pred.parquet"), index=False)
DV = pd.DataFrame(vals)
DV.to_csv(os.path.join(OUT, "dir_val.csv"), index=False)
pd.DataFrame(seeds).to_csv(os.path.join(OUT, "dir_seeds.csv"), index=False)
# узгодженість вибору найкращої гібридної для абляції з валідаційними оцінками
for a in AS:
    for lab in LB:
        ch = jload(os.path.join(RU, "dl", "dir", a, f"{lab}_h14", "ablation_choice.json"))
        v = DV[(DV.asset == a) & (DV.h == 14) & (DV.label == lab) & (DV.kind == "hyb") & (DV.fs == "TEC")]
        assert (
            v.loc[v.val.idxmax(), "model"] == ch["best_hybrid"]
        ), f"{a} {lab}: найкраща гібридна для абляції ≠ найкращій за валідацією"
del rows, D

# ================= волатильність
rows, vals = [], []


def add_v(a, h, kind, model, fs, variant, d):
    """Додає прогноз волатильності до таблиці vol_pred і рахує нечислові або недодатні прогнози."""
    r, y, rv, yh, s2 = d
    s2 = np.asarray(s2, float)
    bad = int((~np.isfinite(s2) | (s2 <= 0))[np.isfinite(rv)].sum())
    if bad:
        chk["nonfinite"].append(f"vol {a} h{h} {kind} {model} {fs} {variant}: {bad}")
    rows.append(
        pd.DataFrame(
            dict(
                asset=a,
                h=np.int16(h),
                kind=kind,
                model=model,
                fs=fs,
                variant=variant,
                row=np.asarray(r, np.int32),
                y=np.asarray(y, float),
                rv=np.asarray(rv, float),
                yhat=np.asarray(yh, float),
                sig2=s2,
            )
        )
    )
    chk["n_series"][f"vol_{kind}"] = chk["n_series"].get(f"vol_{kind}", 0) + 1


def src_tag(h, m):
    """Протокол, за яким отримано прогноз волатильності (v2.0 або v3.0)."""
    return "v2.0" if vol_src(h, m) else "v3.0"


for a in AS:
    for h in HS:
        ytrue, rvtrue = U.target_u(a, "vol", h)
        for b in BASES:
            j = jload(os.path.join(vol_base_dir(a, h, b), "done.json"))
            seen(f"vol base {'v2.0' if h <= 21 else 'v3.0'}", j["regime"])
            for v in ("wf", "static"):
                add_v(a, h, "base", b, "", v, vol_base(a, h, b, v))
            vv = pd.read_parquet(os.path.join(vol_base_dir(a, h, b), "val.parquet"))
            vals.append(
                dict(
                    asset=a,
                    h=h,
                    kind="base",
                    model=b,
                    fs="",
                    val=float(np.mean([V.qlike(g.rv, g.sig2) for _, g in vv.groupby("part")])),
                    src="v2.0" if h <= 21 else "v3.0",
                )
            )
        for fs in ("TE", "TEC"):
            for m in ML_VOL:
                j = jload(os.path.join(vol_ml_dir(a, h, fs, m), "done.json"))
                seen(f"vol ml {src_tag(h, m)}", j["regime"])
                assert not j["folds_only"] and len(j["blocks"]) == len(blocks(a))
                for v in ("wf", "static"):
                    d = vol_ml(a, h, fs, m, v)
                    assert np.allclose(d[1], ytrue[d[0]], equal_nan=True)
                    add_v(a, h, "ml", m, fs, v, d)
                vals.append(
                    dict(
                        asset=a,
                        h=h,
                        kind="ml",
                        model=m,
                        fs=fs,
                        val=j["val_crit_mean"],
                        best_cfg_id=j["best_cfg_id"],
                        n_cfg=j["n_cfg"],
                        src=src_tag(h, m),
                    )
                )
            for arch in HYB + (REF if fs == "TEC" else []):
                kind = "hyb" if arch in HYB else "ref"
                c, vq, bj = vol_dl_best(a, h, fs, arch)
                seen(f"vol dl {src_tag(h, arch)}", bj["regime"])
                for v in ("wf", "static"):
                    d, _, rg = vol_dl(a, h, fs, arch, v)
                    seen(f"vol dl {src_tag(h, arch)}", rg)
                    add_v(a, h, kind, arch, fs, v, d)
                vals.append(
                    dict(
                        asset=a, h=h, kind=kind, model=arch, fs=fs, val=vq, best_cfg_id=c, n_cfg=4, src=src_tag(h, arch)
                    )
                )
        for fs in ABL:
            for m in ML_VOL:
                j = jload(os.path.join(vol_ml_dir(a, h, fs, m, True), "done.json"))
                src = jload(os.path.join(vol_ml_dir(a, h, "TEC", m), "done.json"))
                seen(f"vol ml {src_tag(h, m)}", j["regime"])
                ok = j["best_cfg"] == src["best_cfg"] and (j.get("fixed_src_cfg_id") in (None, src["best_cfg_id"]))
                if not ok:
                    chk["abl_cfg_mismatch"].append(f"vol {a} {h} {fs} {m}")
                add_v(a, h, "ml_abl", m, fs, "wf", vol_ml(a, h, fs, m, "wf", True))
    # абляція найкращої гібридної (h = 14, v2.0)
    ch = jload(os.path.join(RES, "vol_dl", a, "h14", "ablation_choice.json"))
    assert vol_dl_best(a, 14, "TEC", ch["best_hybrid"])[0] == ch["cfg"]
    for fs in ABL:
        d, _, rg = vol_dl(a, 14, fs, ch["best_hybrid"] + "_fixTEC", "wf", cfg=ch["cfg"])
        seen("vol dl v2.0", rg)
        add_v(a, 14, "hyb_abl", ch["best_hybrid"], fs, "wf", d)
    print("волатильність", a, flush=True)
P = pd.concat(rows, ignore_index=True)
P.to_parquet(os.path.join(OUT, "vol_pred.parquet"), index=False)
pd.DataFrame(vals).to_csv(os.path.join(OUT, "vol_val.csv"), index=False)
chk["regimes"] = {k: sorted(v) for k, v in chk["regimes"].items()}
for k, v in chk["regimes"].items():
    assert v == [REG2 if "v2.0" in k else REG3], (k, v)
json.dump(chk, open(os.path.join(OUT, "load_checks.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(
    json.dumps(
        {k: (v if not isinstance(v, list) or len(v) < 8 else f"{len(v)} записів") for k, v in chk.items()},
        ensure_ascii=False,
        indent=1,
    )
)
