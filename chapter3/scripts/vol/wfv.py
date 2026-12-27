"""Протокол v2.0: схема валідації прогнозу волатильності і захист тесту (підрозділ 3.1, формули (3.23)–(3.25)).

Тест — останні 20 % вибірки, 5 валідаційних відрізків безпосередньо перед тестом (250 / 183 / 250 рядків), щорічне
перенавчання на розширюваному вікні (блоки 252 / 365 / 252 рядки), статичний варіант — модель першого блоку на весь
тест. Межі — exp_d/wf.py (від буфера не залежать).
Буфер — 301 рядок для всіх активів (формула (3.24)): max_j W_j + L − 1 = 272 (процентильний ранг волатильності) + 29;
очищення за горизонтом цілі (h ≤ 21 < 301) виконується автоматично; навчальна частина — [0; s − 301).
Захист тесту: частини test і b1…bK обчислюються лише після фіксації протоколу v2.0 (protocol/protocol_lock_v2.json;
контрольні суми коду, протоколу й даних мають збігатися з останніми записаними — require_lock()). До фіксації — лише
5 відрізків.
"""

import os, sys, json, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exp_d"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exp"))
from wf import parts_wf, bounds, TEST_SHARE_WF
from targets import ROOT, H_MAX

GAP_V = 301
INNER_SHARE = 0.15
INNER_GAP_ML = H_MAX  # класичні моделі і HAR: очищення за найбільшим горизонтом
LOCK_V2 = os.path.join(ROOT, "protocol", "protocol_lock_v2.json")


def parts_v(a, gap=GAP_V, with_blocks=True, folds_only=False):
    """[(назва, train_idx, eval_idx)]: fold1…fold5, test (статичний), b1…bK. Очищення — за h_max = 21 для всіх
    горизонтів (навчальні рядки однакові для h = 5 / 14 / 21; при буфері 301 очищення не діє)."""
    P = parts_wf(a, TEST_SHARE_WF, gap, h=H_MAX, with_blocks=with_blocks)
    if folds_only:
        P = [p for p in P if p[0].startswith("fold")]
    ts = bounds(a)[1]
    out = []
    for n, tr, ev in P:
        assert tr[-1] + H_MAX < ev[0], "ціль навчального рядка заходить у частину оцінювання"
        if n.startswith("fold"):
            # ціль рядка t використовує r_{t+1..t+h}: рядки t ≥ ts − 21 5-го відрізка мали б цілі з доходностями тесту —
            # з оцінювання відрізків вилучаються (для всіх h однаково; 5-й відрізок: 250 → 229 / 183 → 162 рядки)
            ev = ev[ev + H_MAX < ts]
            assert len(ev) and ev[-1] + H_MAX < ts, "ціль рядка валідаційного відрізка використовує доходності тесту"
        out.append((n, tr, ev))
    return out


def test_start(a):
    """Перший рядок тесту активу."""
    return bounds(a)[1]


def lock_name(prefix, out, *extra):
    """Ім'я блокування «один екземпляр» за повним шляхом каталогу виходу (різні каталоги з однаковою назвою не
    конфліктують)."""
    tag = hashlib.sha256((os.path.abspath(out) + "|" + "|".join(map(str, extra))).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{os.path.basename(os.path.normpath(out))}_{tag}"


def regime():
    """Мітка режиму для всіх виходів: час фіксації протоколу v2.0 або «до фіксації». Результати іншого режиму не
    використовуються повторно."""
    if not os.path.exists(LOCK_V2):
        return "до фіксації"
    return "фіксація " + json.load(open(LOCK_V2, encoding="utf-8"))["fixed_at"]


def sha256(p):
    """Контрольна сума SHA-256 файла."""
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def require_lock(what):
    """Дозвіл на обчислення тесту для цілей волатильності: протокол v2.0 зафіксовано і зафіксований код не змінено
    (зміни після фіксації — лише через розділ amendments файла фіксації)."""
    if not os.path.exists(LOCK_V2):
        raise SystemExit(
            f"{what}: протокол v2.0 не зафіксовано (немає {os.path.relpath(LOCK_V2, ROOT)}) — тест для цілей волатильності "
            f"не обчислюється; для пробних прогонів — --folds_only."
        )
    L = json.load(open(LOCK_V2, encoding="utf-8"))
    cur = dict(L["sha256"])
    for am in L.get("amendments", []):
        cur.update(am.get("sha256", {}))
    cur = {f: h for f, h in cur.items() if h is not None}  # null — файл вилучено поправкою
    bad = [f for f, h in cur.items() if os.path.exists(os.path.join(ROOT, f)) and sha256(os.path.join(ROOT, f)) != h]
    missing = [f for f in cur if not os.path.exists(os.path.join(ROOT, f))]
    if bad or missing:
        raise SystemExit(
            f"{what}: код, протокол або дані не збігаються з зафіксованими у протоколі v2.0: {bad + missing}"
        )
    return L


def guard_parts(P, a, allow_test):
    """Перевірка перед обчисленням: без дозволу — жодного рядка оцінювання з тесту."""
    if allow_test:
        return
    ts = test_start(a)
    for n, tr, ev in P:
        if ev.max() >= ts:
            raise SystemExit(f"частина {n} ({a}) містить рядки тесту, а дозволу немає")
