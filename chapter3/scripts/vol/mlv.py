"""Класичні моделі з регресійним виходом для прогнозу y = ln RV^(h) (підрозділ 3.1, формули (3.11), (3.13)–(3.15),
табл. 3.6): регресійні аналоги шести класифікаторів exp/ml.py.

Фіксовані списки конфігурацій випадкового пошуку (однакові для всіх активів, горизонтів і наборів ознак):
  Lasso (ℓ1)            α ∈ [10⁻⁵; 10⁰] (лог.), 40;
  гребенева регресія    α ∈ [10⁻²; 10⁴] (лог.), 40;
  SGD                   квадратичні втрати / Губер (ε = 1,35), ℓ2 / elastic net, α ∈ [10⁻⁶; 10⁻¹] (лог.),
                        l1_ratio ∈ [0,05; 0,95], 40;
  k-NN                  k ∈ {5, 7, …, 301}, ваги рівні / за відстанню, метрика ℓ1 / ℓ2, 40;
  випадковий ліс        300 / 500 дерев, глибина, листок, частка ознак — як для напряму, 20;
  гауссівський процес   точний, останні 1 000 рядків навчальної частини; RBF / Матерн 3/2 (+ білий шум), 2.
Ознаки — z-оцінка за навчальною частиною (обрізання ±10, r3.scale_*); ціль стандартизується за навчальною частиною
(для MSE — тотожне перетворення; шкала α Lasso і SGD задана для стандартизованої цілі), прогноз повертається в шкалу ln
           RV.
Поправка зміщення (3.11): σ̂² = exp(ŷ + s²/2), s² — дисперсія позавибіркових залишків моделі тієї самої конфігурації,
навченої на внутрішній навчальній частині (перші 85 % навчальних рядків без останніх 21), на внутрішній перевірці
(останні 15 %); прогноз — моделлю, навченою на всій навчальній частині.
"""

import numpy as np, warnings
from sklearn.linear_model import Lasso, Ridge, SGDRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel as Ck
from r3 import scale_fit, scale_apply
from targets import inner_split

warnings.filterwarnings("ignore")
MODELS_V = ["Lasso", "Ridge", "SGD", "kNN", "RF", "GP"]
N_ITER = {"Lasso": 40, "Ridge": 40, "SGD": 40, "kNN": 40, "RF": 20, "GP": 2}
N_GP = 1000
INNER_SHARE, INNER_GAP = 0.15, 21


def sample_configs(model):
    """Фіксований список конфігурацій (зерно 2000 + номер моделі)."""
    r = np.random.default_rng(2000 + MODELS_V.index(model))
    n = N_ITER[model]
    out = []
    for i in range(n):
        if model == "Lasso":
            out.append(dict(alpha=float(10 ** r.uniform(-5, 0))))
        elif model == "Ridge":
            out.append(dict(alpha=float(10 ** r.uniform(-2, 4))))
        elif model == "SGD":
            loss = ["squared_error", "huber"][r.integers(2)]
            pen = ["l2", "elasticnet"][r.integers(2)]
            out.append(
                dict(
                    loss=loss,
                    alpha=float(10 ** r.uniform(-6, -1)),
                    penalty=pen,
                    l1_ratio=float(r.uniform(0.05, 0.95)) if pen == "elasticnet" else 0.15,
                )
            )
        elif model == "kNN":
            out.append(
                dict(
                    n_neighbors=int(2 * r.integers(2, 151) + 1),
                    weights=["uniform", "distance"][r.integers(2)],
                    p=int(r.integers(1, 3)),
                )
            )
        elif model == "RF":
            out.append(
                dict(
                    n_estimators=int(r.choice([300, 500])),
                    max_depth=[3, 4, 5, 6, 8, 10, 12, None][r.integers(8)],
                    min_samples_leaf=int(r.choice([5, 10, 20, 50, 100])),
                    max_features=[0.1, 0.2, 0.3, "sqrt"][r.integers(4)],
                )
            )
        elif model == "GP":
            out.append(dict(kernel=["rbf", "matern32"][i]))
    return out


def fit_predict(model, cfg, Xtr, ytr, Xpred_list, seed=0, n_jobs=2):
    """Навчання на стандартизованих (Xtr, ytr) і прогноз ŷ (шкала ln RV) для кожної матриці Xpred_list."""
    my, sy = float(np.mean(ytr)), float(np.std(ytr))
    sy = sy if sy > 0 else 1.0
    ys = (ytr - my) / sy
    if model == "Lasso":
        m = Lasso(alpha=cfg["alpha"], max_iter=100000, tol=1e-4, precompute=True).fit(
            Xtr, ys
        )  # матриця Грама: у ≈ 200 разів швидше (виміряно на пробних прогонах)
    elif model == "Ridge":
        m = Ridge(alpha=cfg["alpha"]).fit(Xtr, ys)
    elif model == "SGD":
        m = SGDRegressor(
            loss=cfg["loss"],
            epsilon=1.35,
            alpha=cfg["alpha"],
            penalty=cfg["penalty"],
            l1_ratio=cfg["l1_ratio"],
            max_iter=3000,
            tol=1e-4,
            random_state=seed,
        ).fit(Xtr, ys)
    elif model == "kNN":
        m = KNeighborsRegressor(
            n_neighbors=min(cfg["n_neighbors"], len(ys) - 1), weights=cfg["weights"], p=cfg["p"]
        ).fit(Xtr, ys)
    elif model == "RF":
        m = RandomForestRegressor(**cfg, n_jobs=n_jobs, random_state=seed).fit(Xtr, ys)
    elif model == "GP":
        p = Xtr.shape[1]
        base = RBF(length_scale=np.sqrt(p)) if cfg["kernel"] == "rbf" else Matern(length_scale=np.sqrt(p), nu=1.5)
        k = Ck(1.0) * base + WhiteKernel(noise_level=1.0)
        m = GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=0, random_state=seed).fit(
            Xtr[-N_GP:], ys[-N_GP:]
        )
    else:
        raise ValueError(model)
    return [np.asarray(m.predict(X), float) * sy + my for X in Xpred_list]


def _fit_transform(Xtr):
    """z-оцінка, підігнана на Xtr (обрізання ±10)."""
    mu, sd = scale_fit(Xtr)
    return lambda X: scale_apply(X, mu, sd)


def fit_predict_s2(model, cfg, Xr_tr, ytr, Xr_pred_list, seed=0, n_jobs=2, inner_gap=INNER_GAP, share=INNER_SHARE):
    """Xr_* — сирі ознаки (обробка — тут, окремо для внутрішньої і повної навчальних частин); рядки Xr_tr —
              хронологічні,
    без пропусків усередині. Повертає ([ŷ для кожної матриці], s², ŷ внутрішньої перевірки)."""
    itr, iva = inner_split(len(ytr), inner_gap, share)
    f = _fit_transform(Xr_tr[itr])
    pv = fit_predict(model, cfg, f(Xr_tr[itr]), ytr[itr], [f(Xr_tr[iva])], seed, n_jobs)[0]
    s2 = float(np.var(ytr[iva] - pv, ddof=1))
    f = _fit_transform(Xr_tr)
    preds = fit_predict(model, cfg, f(Xr_tr), ytr, [f(X) for X in Xr_pred_list], seed, n_jobs)
    return preds, s2, pv
