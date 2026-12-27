"""Протокол v3.0: сьома класична модель — градієнтний бустинг дерев рішень на гістограмах для обох задач (підрозділ 3.1,
формула (3.16), табл. 3.6; доповнення № 1 до протоколу v3.0, внесене 25.10.2026 до запуску розрахунку).

scikit-learn HistGradientBoostingClassifier / Regressor (алгоритм LightGBM). Фіксований список 40 конфігурацій
випадкового пошуку (зерно 3000; однаковий для всіх активів, горизонтів, розміток і наборів):
  крок навчання ∈ [0,01; 0,2] (лог.), кількість дерев {100, 200, 400}, листків {7, 15, 31}, глибина {без обмеження, 3,
  5}, мін. листок {20, 50, 100, 200}, ℓ2-штраф ∈ [10⁻³; 10] (лог.), частка ознак на вузол {0,3; 0,6; 1,0}.
Вбудована рання зупинка вимкнена (вона відкладає випадкові рядки, що для часових рядів некоректно); зерно моделі — 0.
Напрям: логістичні втрати без ваг класів (зважування в scikit-learn 1.9 сповільнює навчання приблизно в 20 разів),
імовірність приводиться до рівних апріорних імовірностей класів (logit p − logit π₊, формула (3.2); як k-NN і
гауссівський процес) — ROC-AUC від цього не змінюється.
Волатильність: квадратичні втрати на стандартизованому ln RV (як mlv.py); σ̂² = exp(ŷ + s²/2), s² — позавибіркове на
внутрішній перевірці (останні 15 % навчальних рядків, проміжок max(21, h); як mlv.fit_predict_s2).
Ознаки — z-оцінка за навчальною частиною з обрізанням ±10 (для дерев майже не впливає; лишається для однаковості).
"""

import numpy as np, warnings
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from r3 import scale_fit, scale_apply, prior_correct
from targets import inner_split

warnings.filterwarnings("ignore")
NAME = "HGB"
N_ITER = 40
INNER_SHARE = 0.15


def sample_configs():
    """40 конфігурацій градієнтного бустингу (зерно 3000; однакові для всіх одиниць)."""
    r = np.random.default_rng(3000)
    out = []
    for _ in range(N_ITER):
        out.append(
            dict(
                learning_rate=float(10 ** r.uniform(-2, np.log10(0.2))),
                max_iter=int(r.choice([100, 200, 400])),
                max_leaf_nodes=int(r.choice([7, 15, 31])),
                max_depth=[None, 3, 5][r.integers(3)],
                min_samples_leaf=int(r.choice([20, 50, 100, 200])),
                l2_regularization=float(10 ** r.uniform(-3, 1)),
                max_features=float(r.choice([0.3, 0.6, 1.0])),
            )
        )
    return out


def _kw(cfg, seed):
    """Параметри HistGradientBoosting: конфігурація без вбудованої ранньої зупинки, зерно."""
    return dict(**cfg, early_stopping=False, random_state=seed)


def fit_predict_cls(cfg, Xtr, ytr, Xpred_list, seed=0, n_jobs=2):
    """(Xtr масштабовані, ytr ∈ {−1, +1}) → P(+1), приведена до рівних апріорних імовірностей класів."""
    yb = (ytr == 1).astype(int)
    prev = yb.mean()
    with threadpool_limits(limits=n_jobs, user_api="openmp"):
        m = HistGradientBoostingClassifier(loss="log_loss", **_kw(cfg, seed)).fit(Xtr, yb)
        return [prior_correct(m.predict_proba(X)[:, 1], prev) for X in Xpred_list]


def fit_predict_reg(cfg, Xtr, ytr, Xpred_list, seed=0, n_jobs=2):
    """Регресія на стандартизованому ln RV; прогнози в шкалі ln RV для кожного масиву Xpred_list."""
    my, sy = float(np.mean(ytr)), float(np.std(ytr))
    sy = sy if sy > 0 else 1.0
    with threadpool_limits(limits=n_jobs, user_api="openmp"):
        m = HistGradientBoostingRegressor(loss="squared_error", **_kw(cfg, seed)).fit(Xtr, (ytr - my) / sy)
        return [np.asarray(m.predict(X), float) * sy + my for X in Xpred_list]


def fit_predict_s2(cfg, Xr_tr, ytr, Xr_pred_list, seed=0, n_jobs=2, inner_gap=21, share=INNER_SHARE):
    """Як mlv.fit_predict_s2 (обробка — z-оцінка): ([ŷ для кожної матриці], s², ŷ внутрішньої перевірки)."""
    itr, iva = inner_split(len(ytr), inner_gap, share)
    mu, sd = scale_fit(Xr_tr[itr])
    pv = fit_predict_reg(
        cfg, scale_apply(Xr_tr[itr], mu, sd), ytr[itr], [scale_apply(Xr_tr[iva], mu, sd)], seed, n_jobs
    )[0]
    s2 = float(np.var(ytr[iva] - pv, ddof=1))
    mu, sd = scale_fit(Xr_tr)
    preds = fit_predict_reg(
        cfg, scale_apply(Xr_tr, mu, sd), ytr, [scale_apply(X, mu, sd) for X in Xr_pred_list], seed, n_jobs
    )
    return preds, s2, pv
