"""Протокол v3.0 — спільний модуль аналізу (scripts/ana_u; підрозділ 3.1, формули (3.26)–(3.34)).

Читання прогнозів тесту і валідаційних оцінок обох задач за єдиною схемою (results/u3; для волатильності h = 5 / 14 / 21
— результати протоколу v2.0 у results/vol_ml, vol_dl, vol_base, крім градієнтного бустингу, який рахується за v3.0 для
всіх горизонтів). Порівняння двох прогнозів: різниця метрики з 95 % ДІ стаціонарного блокового бутстрепу днів тесту
(2 000 повторень, середній блок max(20, h); ті самі індекси для обох прогнозів; ROC-AUC перераховується на кожній
бутстреп-вибірці) і двобічний тест Дібольда–Маріано на різниці денних втрат (log-loss або QLIKE; HAC Ньюї–Веста,
Бартлетт, лаг h − 1); чутливість — лаг 2h і поправка Гарві–Лейборна–Ньюболда з t-розподілом (T − 1).
Ансамбль зерен мереж: напрям — середнє ймовірностей; волатильність — σ̂² = середнє σ̂²_s, ŷ = середнє ŷ_s.
"""

import os, sys, json, glob, numpy as np, pandas as pd
from functools import lru_cache
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SCR = os.path.dirname(HERE)
for p in ("exp", "exp_d", "vol", "ana", "uni"):
    sys.path.insert(0, os.path.join(SCR, p))
import uni as U
import targets as T, volm as V
from r3 import ROOT
from wf import blocks
from ana import (
    auc,
    cls_metrics,
    ll_series,
    stat_boot_idx,
    boot_weights,
    auc_w,
    boot_ci_p,
    bh,
    holm,
    dsr,
    pbo_cscv,
    econ_metrics,
    crisis_windows,
    EPS,
)
from vol_ana import mcs

RES = os.path.join(ROOT, "results")
RU = os.path.join(RES, "u3")
OUT = os.path.join(ROOT, "analysis", "u3")
os.makedirs(OUT, exist_ok=True)
AS = ["SPX", "BTC", "BRENT"]
HS = list(U.HS_U)
LB = list(U.LABEL_KINDS)
FAM = ["ENT", "MF", "RQA", "NVG"]
ABL = [f"TE+{g}" for g in FAM] + [f"TEC-{g}" for g in FAM] + ["TE"]
ML_DIR = ["LR", "Ridge", "SGD", "kNN", "RF", "GP", "HGB"]
ML_VOL = ["Lasso", "Ridge", "SGD", "kNN", "RF", "GP", "HGB"]
ML_V2 = ML_VOL[:6]
HYB = ["LSTMFCN", "GRUFCN", "MACNN", "TapNet"]
REF = ["FCN", "ResNet", "InceptionTime", "RNN", "GRU"]
BASES = ["HAR", "HARVIX", "GARCH", "NAIVE", "MEAN"]
COST = {"SPX": 5e-4, "BTC": 1e-3, "BRENT": 5e-4}
PER = {"SPX": 252, "BTC": 365, "BRENT": 252}
REG3 = U.regime_u()
B_BOOT = 2000


def block_len(h):
    """Середня довжина блоку бутстрепу: max(20, h)."""
    return max(20, int(h))


# ---------------- частини схеми
@lru_cache(maxsize=64)
def parts(a, h):
    """Частини єдиної схеми для (актив, h): назва → (навчальні рядки, рядки оцінювання)."""
    return {n: (tr, ev) for n, tr, ev in U.parts_u(a, h)}


def test_rows(a, h=14):
    """Рядки тесту, на яких оцінюються прогнози горизонту h."""
    return parts(a, h)["test"][1]


def static_train(a, h=14):
    """Навчальні рядки статичної моделі."""
    return parts(a, h)["test"][0]


def check_rows(a, h, r):
    """Перевірка: рядки прогнозу збігаються з рядками тесту."""
    assert np.array_equal(np.asarray(r), test_rows(a, h)), f"{a} h{h}: рядки прогнозу ≠ рядки тесту"


# ---------------- напрям: читання прогнозів
def _key(h, lab=None):
    """Назва каталогу результатів: «<мітка>_h<h>» або «h<h>»."""
    return f"{lab}_h{h}" if lab else f"h{h}"


def dir_ml_dir(a, h, lab, fs, m, fix=False):
    """Каталог результатів класичної моделі прогнозу напряму (fix — абляція з конфігурацією T + E + C)."""
    return os.path.join(RU, "ml", "dir", a, _key(h, lab), fs, m + ("_fixTEC" if fix else ""))


def jload(f):
    """Читання JSON."""
    return json.load(open(f, encoding="utf-8"))


def dir_ml(a, h, lab, fs, m, variant="wf", fix=False):
    """(row, y, p) прогнозу тесту класичної моделі для напряму."""
    d = pd.read_parquet(
        os.path.join(dir_ml_dir(a, h, lab, fs, m, fix), f"test_{variant}.parquet"), columns=["row", "y", "p"]
    )
    check_rows(a, h, d.row.values)
    return d.row.values, d.y.values.astype(float), d.p.values.astype(float)


def dl_dir(task, a, h, lab, fs, arch):
    """Каталог результатів мережі (task = dir або vol) за протоколом v3.0."""
    return os.path.join(RU, "dl", task, a, _key(h, lab), fs, arch)


def dl_best(task, a, h, lab, fs, arch):
    """(номер обраної конфігурації, best.json) мережі."""
    j = jload(os.path.join(dl_dir(task, a, h, lab, fs, arch), "best.json"))
    return int(j["best_cfg_id"]), j


def _dl_files(d, cfg, variant, a, s):
    """Файли прогнозу тесту мережі для зерна s: річні блоки (wf) або статична модель."""
    if variant == "static":
        return [os.path.join(d, f"cfg{cfg}_static_s{s}.parquet")]
    return [os.path.join(d, f"cfg{cfg}_b{k}_s{s}.parquet") for k in range(1, len(blocks(a)) + 1)]


def dl_seeds(d, cfg, variant, a, cols):
    """Прогнози тесту трьох зерен мережі (стовпці cols); рядки зерен мають збігатися."""
    per = []
    for s in (0, 1, 2):
        D = pd.concat([pd.read_parquet(f, columns=cols) for f in _dl_files(d, cfg, variant, a, s)], ignore_index=True)
        per.append(D)
    r = per[0].row.values
    for p in per:
        assert np.array_equal(p.row.values, r)
    return per


def dir_dl(a, h, lab, fs, arch, variant="wf", cfg=None, fix=False):
    """(row, y, p ансамблю 3 зерен, [p зерен], cfg). fix=True — абляція (каталог <мережа>_fixTEC, конфігурація cfg)."""
    d = dl_dir("dir", a, h, lab, fs, arch + ("_fixTEC" if fix else ""))
    if cfg is None:
        cfg = dl_best("dir", a, h, lab, fs, arch)[0]
    per = dl_seeds(d, cfg, variant, a, ["row", "y", "p", "regime"])
    r = per[0].row.values
    check_rows(a, h, r)
    ps = np.vstack([p.p.values.astype(float) for p in per])
    return r, per[0].y.values.astype(float), ps.mean(0), ps, cfg, {p.regime.iloc[0] for p in per}


# ---------------- волатильність: читання прогнозів (row, y, rv, yhat, sig2)
VCOLS = ["row", "y", "rv", "yhat", "sig2"]


def vol_src(h, m):
    """True — результати v2.0 (h ≤ 21: 6 класичних, мережі, бази); інакше results/u3 (h = 42, 63 і бустинг для всіх h)."""
    return h <= 21 and m.replace("_fixTEC", "") != "HGB"


def vol_ml_dir(a, h, fs, m, fix=False):
    """Каталог результатів класичної моделі волатильності (протокол v2.0 або v3.0, vol_src)."""
    base = os.path.join(RES, "vol_ml") if vol_src(h, m) else os.path.join(RU, "ml", "vol")
    return os.path.join(base, a, f"h{h}", fs, m + ("_fixTEC" if fix else ""))


def vol_ml(a, h, fs, m, variant="wf", fix=False):
    """(row, y, rv, yhat, sig2) прогнозу тесту класичної моделі волатильності."""
    d = pd.read_parquet(os.path.join(vol_ml_dir(a, h, fs, m, fix), f"test_{variant}.parquet"), columns=VCOLS)
    check_rows(a, h, d.row.values)
    return tuple(d[c].values for c in VCOLS)


def vol_base_dir(a, h, b):
    """Каталог результатів бази прогнозу волатильності (протокол v2.0 для h ≤ 21, інакше v3.0)."""
    return os.path.join(RES, "vol_base" if h <= 21 else os.path.join("u3", "base"), a, f"h{h}", b)


def vol_base(a, h, b, variant="wf"):
    """(row, y, rv, yhat, sig2) прогнозу тесту бази."""
    d = pd.read_parquet(os.path.join(vol_base_dir(a, h, b), f"test_{variant}.parquet"), columns=VCOLS)
    check_rows(a, h, d.row.values)
    return tuple(d[c].values for c in VCOLS)


def vol_dl_dir(a, h, fs, arch):
    """Каталог результатів мережі прогнозу волатильності (протокол v2.0 для h ≤ 21, інакше v3.0)."""
    return os.path.join(RES, "vol_dl", a, f"h{h}", fs, arch) if h <= 21 else dl_dir("vol", a, h, None, fs, arch)


def vol_dl_best(a, h, fs, arch):
    """(номер обраної конфігурації, її валідаційна QLIKE, best.json) мережі прогнозу волатильності."""
    j = jload(os.path.join(vol_dl_dir(a, h, fs, arch), "best.json"))
    c = int(j["best_cfg_id"])
    mv = j.get("mean_val", j.get("mean_val_qlike"))
    return c, float(mv[c]), j


def vol_dl(a, h, fs, arch, variant="wf", cfg=None):
    """Ансамбль трьох зерен мережі: (row, y, rv, середнє ŷ, середнє σ̂²), σ̂² окремих зерен, режими."""
    d = vol_dl_dir(a, h, fs, arch)
    if cfg is None:
        assert not arch.endswith("_fixTEC"), "для абляції потрібна конфігурація"
        cfg = vol_dl_best(a, h, fs, arch)[0]
    per = dl_seeds(d, cfg, variant, a, VCOLS + ["regime"])
    r = per[0].row.values
    check_rows(a, h, r)
    return (
        (
            r,
            per[0].y.values,
            per[0].rv.values,
            np.mean([p.yhat.values for p in per], 0),
            np.mean([p.sig2.values for p in per], 0),
        ),
        [p.sig2.values for p in per],
        {p.regime.iloc[0] for p in per},
    )


# ---------------- тести
def dm(l1, l0, lag):
    """DM для d = l1 − l0 (HAC Ньюї–Веста, Бартлетт): (stat, p нормальний, p HLN з t(T−1), середнє d). DM < 0 — прогноз
    1 кращий."""
    d = np.asarray(l1, float) - np.asarray(l0, float)
    n = len(d)
    if n <= lag + 2:
        return np.nan, np.nan, np.nan, float(d.mean()) if n else np.nan
    dc = d - d.mean()
    g = [np.dot(dc[k:], dc[: n - k]) / n for k in range(lag + 1)]
    v = g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1))
    st = d.mean() / np.sqrt(max(v, 1e-300) / n)
    hq = lag + 1  # горизонт прогнозу h = lag + 1
    corr = np.sqrt(max((n + 1 - 2 * hq + hq * (hq - 1) / n) / n, 1e-12))
    return float(st), float(2 * stats.norm.sf(abs(st))), float(2 * stats.t.sf(abs(st * corr), n - 1)), float(d.mean())


@lru_cache(maxsize=64)
def bidx(n, h, seed=0):
    """Індекси бутстрепу днів тесту для n днів і горизонту h (однакові для всіх моделей)."""
    return stat_boot_idx(n, B_BOOT, block_len(h), seed)


@lru_cache(maxsize=64)
def bweights(n, h, seed=0):
    """Кратності днів у бутстреп-вибірках (для ROC-AUC на бутстреп-вибірках)."""
    return boot_weights(bidx(n, h, seed), n)


def boot_p(bs):
    """95 % процентильний ДІ і двобічне p бутстрепу для H0: різниця = 0."""
    b = bs[np.isfinite(bs)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    p = 2 * min((b <= 0).mean(), (b >= 0).mean())
    return float(lo), float(hi), float(min(1.0, max(p, 1.0 / len(b))))


def lab_mask(y):
    """Маска днів з мітками ±1."""
    return np.isfinite(y) & (y != 0)


def boot_auc(y, p, W, mask=None):
    """Бутстреп-значення ROC-AUC (B) на днях з мітками ±1 (і маскою)."""
    m = lab_mask(y) if mask is None else lab_mask(y) & mask
    yb = (y[m] == 1).astype(np.float32)
    return auc_w(p[m], yb, W[:, m])


def cmp_dir(a, h, y, p1, p0, seed=0, mask=None):
    """ΔAUC = AUC(p1) − AUC(p0) (> 0 — прогноз 1 кращий), ДІ і p бутстрепу; DM на log-loss (лаг h − 1; чутливість 2h і
    HLN)."""
    W = bweights(len(y), h, seed)
    yy = y if mask is None else np.where(mask, y, np.nan)
    a1, a0 = auc(yy, p1), auc(yy, p0)
    if not (np.isfinite(a1) and np.isfinite(a0)):
        nan = np.nan
        return dict(
            m1=a1,
            m0=a0,
            d=nan,
            ci_lo=nan,
            ci_hi=nan,
            p_boot=nan,
            ll1=nan,
            ll0=nan,
            dm=nan,
            p_dm=nan,
            p_hln=nan,
            dm2h=nan,
            p_dm2h=nan,
            n=int(lab_mask(yy).sum()),
        ), np.full(W.shape[0], np.nan)
    bs = boot_auc(y, p1, W, mask) - boot_auc(y, p0, W, mask)
    lo, hi, pb = boot_p(bs)
    l1, l0 = ll_series(yy, p1), ll_series(yy, p0)
    st, pdm, phln, dmean = dm(l1, l0, h - 1)
    st2, pdm2, _, _ = dm(l1, l0, 2 * h)
    return (
        dict(
            m1=a1,
            m0=a0,
            d=a1 - a0,
            ci_lo=lo,
            ci_hi=hi,
            p_boot=pb,
            ll1=float(l1.mean()),
            ll0=float(l0.mean()),
            dm=st,
            p_dm=pdm,
            p_hln=phln,
            dm2h=st2,
            p_dm2h=pdm2,
            n=int(lab_mask(yy).sum()),
        ),
        bs,
    )


def cmp_vol(h, d1, d0, seed=0, mask=None):
    """ΔQLIKE = QLIKE(d1) − QLIKE(d0) (< 0 — прогноз 1 кращий) на днях з визначеною ціллю: ДІ і p бутстрепу, DM (h − 1;
    2h; HLN)."""
    r1, _, rv, _, s1 = d1
    r0, _, rv0, _, s0 = d0
    assert np.array_equal(r1, r0)
    m = np.isfinite(rv) & (mask if mask is not None else True)
    l1 = V.qlike_series(rv[m], s1[m])
    l0 = V.qlike_series(rv[m], s0[m])
    dd = l1 - l0
    bm = dd[bidx(len(dd), h, seed)].mean(1)
    lo, hi, pb = boot_p(bm)
    st, pdm, phln, _ = dm(l1, l0, h - 1)
    st2, pdm2, _, _ = dm(l1, l0, 2 * h)
    return (
        dict(
            m1=float(l1.mean()),
            m0=float(l0.mean()),
            d=float(dd.mean()),
            ci_lo=lo,
            ci_hi=hi,
            p_boot=pb,
            dm=st,
            p_dm=pdm,
            p_hln=phln,
            dm2h=st2,
            p_dm2h=pdm2,
            n=int(m.sum()),
        ),
        bm,
    )


def qloss(d):
    """Денні втрати QLIKE на днях з визначеною ціллю: (row, loss)."""
    r, _, rv, _, s2 = d
    m = np.isfinite(rv)
    return r[m], V.qlike_series(rv[m], s2[m])


def mse_var(rv, s2):
    """MSE прогнозу дисперсії (формула (3.28), друга рівність) за днями з визначеною ціллю."""
    m = np.isfinite(rv) & np.isfinite(s2)
    return float(np.mean((rv[m] - s2[m]) ** 2))


def page_two_sided(M):
    """Критерій тренду Пейджа: M — блоки × упорядковані умови; двобічне p = 2·min(p↑, p↓)."""
    M = np.asarray(M, float)
    M = M[np.isfinite(M).all(1)]
    up = stats.page_trend_test(M, method="auto")
    dn = stats.page_trend_test(M[:, ::-1], method="auto")
    return dict(
        L=float(up.statistic),
        p_up=float(up.pvalue),
        p_down=float(dn.pvalue),
        p=float(min(1.0, 2 * min(up.pvalue, dn.pvalue))),
        n_blocks=int(M.shape[0]),
        trend=("зростає" if up.pvalue < dn.pvalue else "спадає"),
    )


# ---------------- режими тесту (H7)
@lru_cache(maxsize=8)
def vol21(a):
    """21-денна волатильність доходностей (для верхнього терциля, H7)."""
    r = T.returns(a)
    return pd.Series(r).rolling(21).std().values


def hv_mask(a, h, rows):
    """Верхній терціль 21-денної волатильності на момент прогнозу; межа — за навчальною частиною статичної моделі."""
    v = vol21(a)
    thr = np.nanpercentile(v[static_train(a, h)], 100 * 2 / 3)
    return v[rows] > thr


def crisis_mask(a, rows, pre=20):
    """Маска рядків тесту, що потрапляють у кризові вікна [t0 − pre; t1] головних подій (H7)."""
    m = np.zeros(len(rows), bool)
    for _, i0, i1 in crisis_windows(a, pre):
        m |= (rows >= i0) & (rows <= i1)
    return m


def rule_count(d, q, need, better_sign, agree=False):
    """Кількість значущих покращень / погіршень і висновок за правилом протоколу v3.0 (розд. 1).
    agree=True — «узгоджене» правило (напрям): покращення зараховується, лише якщо й DM вказує на меншу
    денну втрату прогнозу 1 (DM < 0), погіршення — якщо DM > 0. Для волатильності (Δ і DM за тією самою QLIKE) знаки
                                                   збігаються завжди.
    """
    ok_b = (d.dm < 0) if agree else True
    ok_w = (d.dm > 0) if agree else True
    imp = (np.sign(d.d) == better_sign) & (d[q] < 0.05) & ok_b
    wor = (np.sign(d.d) == -better_sign) & (d[q] < 0.05) & ok_w
    b, w = int(imp.sum()), int(wor.sum())
    return b, w, ("приріст" if b >= need else ("погіршення" if w >= need else "не встановлено"))
