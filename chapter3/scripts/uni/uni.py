"""Протокол v3.0 — єдина схема для прогнозу напряму (класифікація) і реалізованої волатильності (регресія)
(підрозділ 3.1, формули (3.1), (3.3), (3.23)–(3.25)).

Спільне для обох задач:
  горизонти h = 5, 14, 21, 42, 63 (основний 14); ознаки T, E, C без дробового диференціювання (prepv.features_v),
  z-оцінка за навчальною частиною кожної моделі, обрізання ±10;
  тест — останні 20 %, 5 валідаційних відрізків безпосередньо перед тестом (250 / 183 / 250), буфер 301 =
  max_j W_j + L − 1 (wfv.GAP_V);
  щорічне перенавчання на розширюваному вікні (основний варіант) і статична модель — блоки exp_d/wf.py;
  ціль рядка t визначена лише для t + h ≤ n − 1 (для волатильності так у targets.py, для напряму мітки останніх h рядків
  вибірки замінюються на NaN тут);
  «горизонт очищення» hh = max(21, h): рядки 5-го відрізка t ≥ s_тест − hh не оцінюються (ціль заходила б у тест),
  проміжок внутрішньої перевірки — hh (класичні моделі, HAR) і hh + L (мережі). Для h ≤ 21 усе тотожне протоколу v2.0
  (wfv.parts_v) — перевіряє check/check_u.py.
Захист тесту: частини test і b1…bK обчислюються лише після фіксації протоколу v3.0 (protocol/protocol_lock_v3.json:
контрольні суми коду й даних мають збігатися з останніми записаними — require_lock_u); до того — лише 5 валідаційних
відрізків (--folds_only).
"""

import os, sys, json, hashlib, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SCR = os.path.dirname(HERE)
for p in ("exp", "exp_d", "vol"):
    sys.path.insert(0, os.path.join(SCR, p))
from wf import parts_wf, bounds, TEST_SHARE_WF
import targets as T
from r3 import ROOT, L_SEQ
from wfv import GAP_V, INNER_SHARE

HS_U = (5, 14, 21, 42, 63)
GAP_U = GAP_V
LABEL_KINDS = ("FH", "TB", "TS")
TASKS = ("dir", "vol")
LOCK = os.path.join(ROOT, "protocol", "protocol_lock_v3.json")
LAB_DIR = os.path.join(ROOT, "labels", "u3")


def hh(h):
    """Горизонт очищення max(21, h)."""
    return max(21, int(h))


def inner_gap_ml(h):
    """Проміжок внутрішньої перевірки класичних моделей і HAR: max(21, h)."""
    return hh(h)


def inner_gap_dl(h):
    """Проміжок внутрішньої перевірки мереж: max(21, h) + L."""
    return hh(h) + L_SEQ


def parts_u(a, h, with_blocks=True, folds_only=False, gap=GAP_U):
    """[(назва, train_idx, eval_idx)]: fold1…fold5, test (статичний), b1…bK — для горизонту h.
    Навчальна частина [0; s − 301) (очищення за h при буфері 301 не діє, h ≤ 63); рядки 5-го відрізка t ≥ s_тест −
    max(21, h) з оцінювання вилучено. Рядки оцінювання тесту — усі (прогноз для всіх днів; рядки без цілі не входять до
    метрик)."""
    P = parts_wf(a, TEST_SHARE_WF, gap, h=h, with_blocks=with_blocks)
    if folds_only:
        P = [p for p in P if p[0].startswith("fold")]
    ts = bounds(a)[1]
    H = hh(h)
    out = []
    for n, tr, ev in P:
        assert tr[-1] + H < ev[0], "ціль навчального рядка заходить у частину оцінювання"
        if n.startswith("fold"):
            ev = ev[ev + H < ts]
            assert len(ev) and ev[-1] + H < ts, "ціль рядка валідаційного відрізка використовує дані тесту"
        out.append((n, tr, ev))
    return out


def n_rows(a):
    """Кількість рядків вибірки активу."""
    return len(T.dates(a))


def label_u(a, kind, h):
    """Мітка напряму {−1, 0, +1} (0 — нейтральна, відкидається), NaN — не визначена (t + h > n − 1)."""
    assert kind in LABEL_KINDS and h in HS_U
    Y = pd.read_parquet(os.path.join(LAB_DIR, f"{a}_labels_u.parquet"), columns=["date", f"{kind}_{h}"])
    assert (pd.to_datetime(Y["date"]).values == T.dates(a)).all(), "дати міток не збігаються з вибіркою"
    y = Y[f"{kind}_{h}"].values.astype(float).copy()
    n = len(y)
    y[n - h :] = np.nan
    return y


def target_u(a, task, h, kind=None):
    """Напрям: (мітка, None); волатильність: (ln RV, RV)."""
    if task == "dir":
        return corrupt_eval(label_u(a, kind, h), a), None
    y, rv = T.target(a, h)
    if os.environ.get("R3_U_CORRUPT"):
        y = corrupt_eval(y, a)
        rv = np.where(np.isfinite(y), np.exp(y), np.nan)
    return y, rv


MIN_CLASS = 10


def fold_defined(y_ev):
    """Відрізок входить до критерію вибору (напрям), якщо серед визначених ненейтральних міток кожного класу ≥ 10 рядків
    (на довгих горизонтах мітки сусідніх днів перекриваються, і відрізок може містити майже один клас — ROC-AUC не
    визначена або визначена за кількома прикладами). Правило однакове для всіх конфігурацій і моделей."""
    v = y_ev[np.isfinite(y_ev) & (y_ev != 0)]
    return bool((v == 1).sum() >= MIN_CLASS and (v == -1).sum() >= MIN_CLASS)


def key_u(task, h, kind=None):
    """Назва каталогу результатів: «<мітка>_h<h>» для напряму, «h<h>» для волатильності."""
    return f"{kind}_h{h}" if task == "dir" else f"h{h}"


def lock_name(prefix, out, *extra):
    """Ім'я файла блокування для одного процесу розрахунку (від шляху виходу і параметрів)."""
    tag = hashlib.sha256((os.path.abspath(out) + "|" + "|".join(map(str, extra))).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{os.path.basename(os.path.normpath(out))}_{tag}"


def regime_u():
    """Режим розрахунку: «до фіксації v3.0» або «фіксація v3.0 <дата>»."""
    if not os.path.exists(LOCK):
        return "до фіксації v3.0"
    return "фіксація v3.0 " + json.load(open(LOCK, encoding="utf-8"))["fixed_at"]


def sha256(p):
    """Контрольна сума SHA-256 файла."""
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def require_lock_u(what):
    """Зупиняє розрахунок тесту, якщо протокол v3.0 не зафіксовано або код чи дані відрізняються від
    останніх записаних контрольних сум (з урахуванням поправок; сума null — файл вилучено)."""
    if not os.path.exists(LOCK):
        raise SystemExit(
            f"{what}: протокол не зафіксовано (немає {os.path.relpath(LOCK, ROOT)}) — тест не обчислюється; "
            f"для пробних прогонів — --folds_only."
        )
    L = json.load(open(LOCK, encoding="utf-8"))
    cur = dict(L["sha256"])
    for am in L.get("amendments", []):
        cur.update(am.get("sha256", {}))
    cur = {f: x for f, x in cur.items() if x is not None}  # null — файл вилучено поправкою
    bad = [f for f, x in cur.items() if os.path.exists(os.path.join(ROOT, f)) and sha256(os.path.join(ROOT, f)) != x]
    missing = [f for f in cur if not os.path.exists(os.path.join(ROOT, f))]
    if bad or missing:
        raise SystemExit(f"{what}: код, протокол або дані не збігаються із зафіксованими: {bad + missing}")
    if os.environ.get("R3_U_CORRUPT"):
        raise SystemExit(
            f"{what}: змінна R3_U_CORRUPT (лише для перевірки на витік) несумісна з розрахунком за протоколом"
        )
    return L


def guard_parts(P, a, allow_test):
    """Зупиняє розрахунок, якщо частина містить рядки тесту, а дозволу (фіксації) немає."""
    if allow_test:
        return
    ts = bounds(a)[1]
    for n, tr, ev in P:
        if ev.max() >= ts:
            raise SystemExit(f"частина {n} ({a}) містить рядки тесту, а дозволу немає")


def corrupt_eval(y, a):
    """Лише для перевірки на витік (check_u.py, до фіксації): R3_U_CORRUPT = «актив:рядок» — цілі рядків ≥ рядок
    замінюються шумом."""
    cor = os.environ.get("R3_U_CORRUPT")
    if not cor:
        return y
    if os.path.exists(LOCK):
        raise SystemExit("R3_U_CORRUPT — лише до фіксації протоколу v3.0")
    if cor.split(":")[0] != a:
        return y
    k = int(cor.split(":")[1])
    y = y.copy()
    m = np.isfinite(y[k:])
    rng = np.random.default_rng(777)
    if set(np.unique(y[np.isfinite(y)])) <= {-1.0, 0.0, 1.0}:
        y[k:][m] = rng.choice([-1.0, 1.0], m.sum())
    else:
        y[k:][m] = rng.normal(-5, 3, m.sum())
    return y
