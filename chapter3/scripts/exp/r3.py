"""Спільні функції обчислювального експерименту розділу 3: читання даних (features/{A}_X.parquet, labels, folds,
features/ffd_meta.csv), набори ознак T + E і T + E + C, стандартизація за навчальною частиною з обрізанням ±10
(формула (3.3)), вхідні послідовності мереж завдовжки L = 30, ваги класів, ROC-AUC, запис результатів з контрольними
точками.
"""

import json, os, sys, numpy as np, pandas as pd

ROOT = os.environ.get("R3_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
H, L_SEQ, CLIP = 14, 30, 10.0

_cache = {}


def load(a):
    """Ознаки, мітки, розбиття і метадані ознак активу (з кешем)."""
    if a in _cache:
        return _cache[a]
    X = pd.read_parquet(os.path.join(ROOT, "features", f"{a}_X.parquet"))
    Y = pd.read_parquet(os.path.join(ROOT, "labels", f"{a}_labels.parquet"))
    F = json.load(open(os.path.join(ROOT, "folds", f"{a}_folds.json"), encoding="utf-8"))
    M = pd.read_csv(os.path.join(ROOT, "features", "ffd_meta.csv"))
    M = M[M.asset == a]
    assert (pd.to_datetime(X["date"]).values == pd.to_datetime(Y["date"]).values).all()
    _cache[a] = (X, Y, F, M)
    return _cache[a]


def columns(a, fs):
    """Назви ознак набору fs (T, TE, TEC, TE+група, TEC−група) у порядку features/ffd_meta.csv."""
    X, Y, F, M = load(a)
    g = dict(zip(M.feature, M.group))
    fam = dict(zip(M.feature, M.family))
    T = [c for c in M.feature if g[c] == "T"]
    E = [c for c in M.feature if g[c] == "E"]
    C = [c for c in M.feature if g[c] == "C"]
    if fs == "T":
        return T
    if fs == "TE":
        return T + E
    if fs == "TEC":
        return T + E + C
    if fs == "C":
        return C
    if fs.startswith("TE+"):
        return T + E + [c for c in C if fam[c] == fs[3:]]
    if fs.startswith("TEC-"):
        return T + E + [c for c in C if fam[c] != fs[4:]]
    raise ValueError(fs)


def scale_fit(Xtr):
    """Середні і стандартні відхилення ознак навчальної частини (формула (3.3))."""
    mu = np.nanmean(Xtr, 0)
    sd = np.nanstd(Xtr, 0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    return mu, sd


def scale_apply(Xp, mu, sd):
    """Стандартизація за статистиками навчальної частини з обрізанням ±10 (формула (3.3)), float32."""
    return np.clip((Xp - mu) / sd, -CLIP, CLIP).astype(np.float32)


def sequences(Xs, idx, L=L_SEQ):
    """Тензор (n, L, p): для рядка t — рядки t-L+1..t (повний неперервний ряд; рядки з t < L-1 не використовуються)."""
    idx = idx[idx >= L - 1]
    from numpy.lib.stride_tricks import sliding_window_view as swv

    W = swv(Xs, L, axis=0)  # (n-L+1, p, L)
    return np.ascontiguousarray(W[idx - (L - 1)].transpose(0, 2, 1)), idx


def balanced_weights(y):
    """Ваги рівних внесків класів: n / (2 n_класу)."""
    w = np.ones(len(y))
    pos = y == 1
    n = len(y)
    w[pos] = n / (2 * pos.sum())
    w[~pos] = n / (2 * (~pos).sum())
    return w


def prior_correct(p, prev):
    """Перетворення ймовірності моделі без ваг класів на «збалансовану»: logit(p) - logit(π+)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p)) - np.log(prev / (1 - prev))
    return 1 / (1 + np.exp(-z))


def auc(y, p):
    """ROC-AUC на днях з мітками ±1 (NaN, якщо таких днів 10 і менше або є лише один клас)."""
    from sklearn.metrics import roc_auc_score

    m = (y != 0) & np.isfinite(y) & np.isfinite(p)
    return roc_auc_score(y[m] == 1, p[m]) if m.sum() > 10 and len(np.unique(y[m])) == 2 else np.nan


# ---- надійність довгого розрахунку: атомарний запис, читання з перевіркою, один екземпляр процесу
def write_parquet(df, path):
    """Запис через тимчасовий файл і os.replace: перерваний запис не залишає пошкодженого файлу контрольної точки."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def write_json(obj, path):
    """Запис JSON через тимчасовий файл (атомарно; для контрольних точок)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, path)


def read_parquet_safe(path):
    """Прочитаний файл або None (немає чи пошкоджений — тоді його буде перераховано)."""
    if not os.path.exists(path):
        return None
    try:
        return pd.read_parquet(path)
    except Exception:
        try:
            os.remove(path)
        except OSError:
            pass
        return None


def read_json_safe(path):
    """JSON або None, якщо файла немає чи він пошкоджений."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def log_error(path, where):
    """Запис трасування помилки в журнал (розрахунок продовжується з наступного елемента)."""
    import traceback, datetime

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"==== {datetime.datetime.now().isoformat(timespec='seconds')} {where}\n{traceback.format_exc()}\n")


_locks = []


def single_instance(name):
    """Виключне блокування файлу results/<name>.lock на весь час роботи процесу; другий екземпляр завершується.
    Блокування знімає ОС після завершення процесу (зокрема аварійного)."""
    path = os.path.join(ROOT, "results", name + ".lock")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, "a+")
    try:
        if os.name == "nt":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"Розрахунок «{name}» уже виконується в іншому вікні — цей запуск зупинено.", flush=True)
        sys.exit(0)
    _locks.append(f)
