"""Класичні моделі прогнозу напряму (підрозділ 3.1, формули (3.2), (3.13)–(3.15), табл. 3.6): простори гіперпараметрів
(фіксовані списки конфігурацій випадкового пошуку), побудова моделей і прогноз «збалансованих» ймовірностей класу +1.

Логістична і гребенева регресія, SGD, k найближчих сусідів, випадковий ліс, гауссівський процес; градієнтний бустинг —
uni/mlu.py.
"""

import numpy as np, warnings
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, Matern, ConstantKernel as Ck
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import KFold
from r3 import balanced_weights, prior_correct

warnings.filterwarnings("ignore")
MODELS = ["LR", "Ridge", "SGD", "kNN", "RF", "GP"]
N_ITER = {"LR": 40, "Ridge": 40, "SGD": 40, "kNN": 40, "RF": 20, "GP": 2}
N_GP = 1000


def sample_configs(model, seed=0):
    """Фіксований список конфігурацій випадкового пошуку (однаковий для всіх наборів ознак, активів і міток)."""
    r = np.random.default_rng(1000 + MODELS.index(model))
    n = N_ITER[model]
    out = []
    for i in range(n):
        if model == "LR":
            out.append(dict(C=float(10 ** r.uniform(-4, 2))))
        elif model == "Ridge":
            out.append(dict(alpha=float(10 ** r.uniform(-2, 4))))
        elif model == "SGD":
            pen = ["l2", "elasticnet"][r.integers(2)]
            out.append(
                dict(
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


def fit_predict(model, cfg, Xtr, ytr, Xpred_list, seed=0, n_jobs=2, extra_w=None):
    """Навчання на (Xtr, ytr ∈ {-1, +1}) і прогноз P(y = +1), приведений до рівних апріорних імовірностей класів."""
    yb = (ytr == 1).astype(int)
    w = balanced_weights(ytr)
    prev = yb.mean()
    if model == "LR":
        m = LogisticRegression(C=cfg["C"], max_iter=3000, class_weight="balanced").fit(Xtr, yb)
        f = lambda X: m.predict_proba(X)[:, 1]
    elif model == "Ridge":
        m = CalibratedClassifierCV(RidgeClassifier(alpha=cfg["alpha"]), method="sigmoid", cv=KFold(3)).fit(
            Xtr, yb, sample_weight=w
        )
        f = lambda X: m.predict_proba(X)[:, 1]
    elif model == "SGD":
        m = SGDClassifier(
            loss="log_loss",
            alpha=cfg["alpha"],
            penalty=cfg["penalty"],
            l1_ratio=cfg["l1_ratio"],
            max_iter=3000,
            tol=1e-4,
            class_weight="balanced",
            random_state=seed,
        ).fit(Xtr, yb)
        f = lambda X: m.predict_proba(X)[:, 1]
    elif model == "kNN":
        m = KNeighborsClassifier(
            n_neighbors=min(cfg["n_neighbors"], len(yb) - 1), weights=cfg["weights"], p=cfg["p"]
        ).fit(Xtr, yb)
        f = lambda X: prior_correct(m.predict_proba(X)[:, 1], prev)
    elif model == "RF":
        if extra_w is None:
            m = RandomForestClassifier(**cfg, class_weight="balanced", n_jobs=n_jobs, random_state=seed).fit(Xtr, yb)
        else:  # ваги класів × ваги унікальності (перевірка чутливості)
            m = RandomForestClassifier(**cfg, n_jobs=n_jobs, random_state=seed).fit(
                Xtr, yb, sample_weight=w * extra_w / np.mean(extra_w)
            )
        f = lambda X: m.predict_proba(X)[:, 1]
    elif model == "GP":
        Xg, yg = Xtr[-N_GP:], yb[-N_GP:]
        prev = yg.mean()
        k = Ck(1.0) * (
            RBF(length_scale=np.sqrt(Xtr.shape[1]))
            if cfg["kernel"] == "rbf"
            else Matern(length_scale=np.sqrt(Xtr.shape[1]), nu=1.5)
        )
        m = GaussianProcessClassifier(kernel=k, n_restarts_optimizer=0, random_state=seed).fit(Xg, yg)
        f = lambda X: prior_correct(m.predict_proba(X)[:, 1], prev)
    return [f(X) for X in Xpred_list]
