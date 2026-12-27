"""Спільні функції аналізу прогнозів розділу 3 (підрозділ 3.1, формули (3.26), (3.27), (3.32), (3.35), (3.37), (3.38)).

Ціни і кризові вікна тесту; метрики класифікації на днях з мітками ±1 і log-loss; економічні метрики стратегії «довга
позиція або поза ринком» (усі дні частини, витрати 5 / 10 / 5 б. п. на зміну позиції); стаціонарний блоковий бутстреп;
поправки БХ і Холма; дефльований коефіцієнт Шарпа (DSR) і ймовірність перенавчання бектесту (PBO, CSCV).
"""

import os, sys, numpy as np, pandas as pd
from functools import lru_cache

R = os.environ.get("R3_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
sys.path.insert(0, os.path.join(R, "scripts", "exp"))
from r3 import load

COST = {"SPX": 5e-4, "BTC": 1e-3, "BRENT": 5e-4}
PER = {"SPX": 252, "BTC": 365, "BRENT": 252}
EPS = 1e-6


# ---------------- ціни, дохідності, режими
@lru_cache(maxsize=8)
def prices(a):
    """Дати, ціни закриття і проста дохідність від t до t + 1 на рядках вибірки."""
    X, Y, F, M = load(a)
    c = Y["close"].values.astype(float)
    r1 = np.full(len(c), np.nan)
    r1[:-1] = c[1:] / c[:-1] - 1  # дохідність від t до t + 1
    return pd.to_datetime(Y["date"]).values, c, r1


@lru_cache(maxsize=8)
def crisis_windows(a, pre=20):
    """Кризові вікна тесту: для 5 головних подій каталогу розділу 2 — [i(t0) − pre; i(t1)] (рядки вибірки)."""
    E = pd.read_csv(os.path.join(R, "folds", "test_events_core.csv"))
    E = E[E.asset == a]
    d = pd.to_datetime(prices(a)[0])
    out = []
    for _, e in E.iterrows():
        i0 = int(np.searchsorted(d, np.datetime64(e.t0)))
        i1 = int(np.searchsorted(d, np.datetime64(e.t1), side="right") - 1)
        out.append((e.event_id, max(0, i0 - pre), i1))
    return out


# ---------------- метрики класифікації (дні з мітками ±1, поріг 0,5)
def _lab(y, p):
    """Мітки (1 — клас +1, 0 — клас −1) і ймовірності на днях з мітками ±1 і скінченним прогнозом."""
    m = np.isfinite(y) & (y != 0) & np.isfinite(p)
    return (y[m] == 1).astype(int), p[m]


def auc(y, p):
    """ROC-AUC на днях з мітками ±1 (формула (3.26)); NaN, якщо таких днів менше 10 або є лише один клас."""
    yb, pp = _lab(y, p)
    if len(yb) < 10 or yb.min() == yb.max():
        return np.nan
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(yb, pp))


def cls_metrics(y, p):
    """Метрики класифікації на днях з мітками ±1: ROC-AUC, MCC, збалансована точність, F1, log-loss
    (формули (3.26)–(3.27)), повнота класів; поріг 0,5."""
    from sklearn.metrics import (
        roc_auc_score,
        matthews_corrcoef,
        balanced_accuracy_score,
        f1_score,
        log_loss,
        recall_score,
    )

    yb, pp = _lab(y, p)
    yh = (pp > 0.5).astype(int)
    pc = np.clip(pp, EPS, 1 - EPS)
    return dict(
        n=len(yb),
        share_up=float(yb.mean()),
        auc=float(roc_auc_score(yb, pp)),
        mcc=float(matthews_corrcoef(yb, yh)),
        ba=float(balanced_accuracy_score(yb, yh)),
        f1=float(f1_score(yb, yh, average="macro")),
        logloss=float(log_loss(yb, pc, labels=[0, 1])),
        rec_up=float(recall_score(yb, yh, pos_label=1, zero_division=0)),
        rec_down=float(recall_score(yb, yh, pos_label=0, zero_division=0)),
        share_pred_up=float(yh.mean()),
    )


def ll_series(y, p):
    """Внесок кожного дня з міткою ±1 у log-loss (порядок днів збережено)."""
    yb, pp = _lab(y, p)
    pc = np.clip(pp, EPS, 1 - EPS)
    return -(yb * np.log(pc) + (1 - yb) * np.log(1 - pc))


# ---------------- економіка (усі дні частини)
def strat_returns(a, rows, p, mode="long", cost_mult=1.0, thr=0.5):
    """Денні дохідності стратегії: позиція в день t за p̂_t (довга, якщо p̂ > 0,5; інакше поза ринком або коротка),
    дохідність t → t + 1, витрати cost × |зміна позиції| (вхід у перший день теж оплачується). Останній день без ціни t
    + 1 — відкидається.
    """
    _, c, r1 = prices(a)
    r = r1[rows]
    ok = np.isfinite(r)
    pos = np.where(p > thr, 1.0, 0.0 if mode == "long" else -1.0)
    dpos = np.abs(np.diff(np.r_[0.0, pos]))
    ret = pos * r - COST[a] * cost_mult * dpos
    return ret[ok], pos[ok]


def econ_metrics(a, ret, pos=None):
    """Річна дохідність, коефіцієнт Шарпа, максимальне просідання і загальна дохідність стратегії."""
    P = PER[a]
    n = len(ret)
    eq = np.cumprod(1 + ret)
    ann = float(eq[-1] ** (P / n) - 1)
    sd = ret.std(ddof=1)
    sr_d = float(ret.mean() / sd) if sd > 0 else 0.0
    mdd = float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min())
    out = dict(ann_ret=ann, sharpe=sr_d * np.sqrt(P), sr_daily=sr_d, mdd=mdd, total=float(eq[-1] - 1), n_days=n)
    if pos is not None:
        out.update(in_mkt=float((pos > 0).mean()), turnover=float(np.abs(np.diff(np.r_[0.0, pos])).sum() / n * P))
    return out


# ---------------- стаціонарний блоковий бутстреп і AUC з вагами
def stat_boot_idx(n, B=2000, mean_block=20, seed=0):
    """Індекси стаціонарного бутстрепу Політіса–Романо (кільцевий): B × n."""
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    start = rng.integers(0, n, size=(B, n))
    new = rng.random((B, n)) < p
    new[:, 0] = True
    idx = np.empty((B, n), np.int64)
    # позиція в блоці: накопичуємо зсув від останнього початку
    pos_start = np.where(new, np.arange(n)[None, :], 0)
    pos_start = np.maximum.accumulate(pos_start, axis=1)
    st = np.take_along_axis(start, pos_start, axis=1)
    idx = (st + (np.arange(n)[None, :] - pos_start)) % n
    return idx


def boot_weights(idx, n):
    """Матриця кратностей днів у бутстреп-вибірках (B × n) для зважених статистик."""
    B = idx.shape[0]
    W = np.zeros((B, n), np.float32)
    np.add.at(W, (np.repeat(np.arange(B), idx.shape[1]), idx.ravel()), 1.0)
    return W


def auc_w(score, yb, W):
    """ROC-AUC для кожного рядка ваг W (B × n) — Манн–Уїтні з вагами (зв'язки — 0,5). yb ∈ {0, 1}."""
    o = np.argsort(score, kind="mergesort")
    s = score[o]
    yo = yb[o]
    Wo = W[:, o]
    g = np.r_[0, np.flatnonzero(np.diff(s) != 0) + 1]  # початки груп однакових значень
    Wp = np.add.reduceat(Wo * yo[None, :], g, axis=1)
    Wn = np.add.reduceat(Wo * (1 - yo)[None, :], g, axis=1)
    cn = np.cumsum(Wn, axis=1) - Wn
    num = (Wp * (cn + 0.5 * Wn)).sum(1)
    den = Wp.sum(1) * Wn.sum(1)
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)


def boot_ci_p(est, bs):
    """95 % ДІ (процентильний) і двобічне p для H0: Δ = 0 (частка бутстреп-значень по інший бік від нуля, × 2)."""
    b = bs[np.isfinite(bs)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    p = 2 * min((b <= 0).mean(), (b >= 0).mean())
    p = min(1.0, max(p, 1.0 / len(b)))
    return float(lo), float(hi), float(p)


# ---------------- тест Дібольда–Маріано (HAC, лаг 13)


def bh(p):
    """Поправка Бенджаміні–Хохберга."""
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def holm(p):
    """Поправка Холма."""
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.maximum.accumulate(p[o] * (n - np.arange(n)))
    return np.minimum(q, 1)


# ---------------- DSR і PBO
def dsr(sr_d, T, skew, kurt, var_trials, N):
    """Дефльований коефіцієнт Шарпа (3.26): денний SR̂, T днів, асиметрія, куртозис (не ексцес), дисперсія SR спроб, N
    спроб."""
    from scipy.stats import norm

    g = 0.5772156649015329
    sr0 = np.sqrt(var_trials) * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e)))
    den = np.sqrt(max(1 - skew * sr_d + (kurt - 1) / 4 * sr_d**2, 1e-12))
    return float(norm.cdf((sr_d - sr0) * np.sqrt(T - 1) / den)), float(sr0)


def pbo_cscv(M, S=16):
    """PBO методом CSCV (3.27): M — T × N матриця денних дохідностей N конфігурацій; критерій — коефіцієнт Шарпа.
    Повертає PBO, медіану λ і частку поділів, у яких обрана конфігурація має SR < 0 на другій половині."""
    from itertools import combinations

    T, N = M.shape
    Tb = T // S
    M = M[: Tb * S]
    blk = M.reshape(S, Tb, N)
    s1 = blk.sum(1)
    s2 = (blk**2).sum(1)
    lam, neg = [], 0
    combs = list(combinations(range(S), S // 2))
    full = np.arange(S)
    for c in combs:
        a = np.array(c)
        b = np.setdiff1d(full, a)

        def sr(ix):
            n = len(ix) * Tb
            mu = s1[ix].sum(0) / n
            var = s2[ix].sum(0) / n - mu**2
            return mu / np.sqrt(np.maximum(var, 1e-18))

        ra, rb = sr(a), sr(b)
        j = int(np.argmax(ra))
        rank = (rb < rb[j]).sum() + 0.5 * ((rb == rb[j]).sum() - 1) + 1  # ранг 1..N на другій половині
        w = rank / (N + 1)
        lam.append(np.log(w / (1 - w)))
        neg += rb[j] < 0
    lam = np.array(lam)
    return float((lam <= 0).mean()), float(np.median(lam)), float(neg / len(combs))
