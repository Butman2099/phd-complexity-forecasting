"""Межі єдиної схеми валідації протоколів v2.0 і v3.0 (підрозділ 3.1, формули (3.23)–(3.25), рис. 3.4, табл. 3.5).

Межі — позиції рядків вибірки:
  тест — останні 20 % рядків: test_start = ⌊n · 0,8⌋;
  5 валідаційних відрізків по FOLD_LEN рядків підряд безпосередньо перед тестом (250 / 183 / 250);
  навчальна частина кожного відрізка — від початку вибірки до (початок відрізка − буфер).
Щорічне перенавчання: тест ділиться на послідовні блоки по BLOCK рядків (рік: 252 торгові дні для S&P 500 і Brent,
365 календарних для BTC-USD); залишок, коротший за половину блоку, приєднується до останнього блоку. Модель блоку b
навчається на рядках [0; s_b − буфер) (розширюване вікно; та сама конфігурація, обрана на валідаційних відрізках)
і прогнозує рядки блоку. Статичний варіант — модель першого блоку (навчальна частина [0; test_start − буфер)) для всього
тесту.
"""

import os, sys, numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(here), "exp"))
from r3 import load, H

TEST_SHARE_WF, GAP_WF = 0.20, 250
N_FOLDS = 5
FOLD_LEN = {"SPX": 250, "BTC": 183, "BRENT": 250}
BLOCK = {"SPX": 252, "BRENT": 252, "BTC": 365}


def bounds(a, test_share=TEST_SHARE_WF):
    """(n, test_start, межі 5 валідаційних відрізків) — позиції рядків вибірки активу (формула (3.23))."""
    n = len(load(a)[0])
    ts = int(np.floor(n * (1 - test_share)))
    f = FOLD_LEN[a]
    return n, ts, [(ts - (N_FOLDS - i) * f, ts - (N_FOLDS - i - 1) * f) for i in range(N_FOLDS)]


def blocks(a, test_share=TEST_SHARE_WF):
    """[(s_b, e_b)] — блоки перенавчання на тесті."""
    n, ts, _ = bounds(a, test_share)
    B = BLOCK[a]
    m = n - ts
    k = max(1, m // B)
    st = [ts + i * B for i in range(k)]
    if m - k * B >= B / 2:
        st.append(ts + k * B)  # довгий залишок — окремий блок; короткий — до останнього
    return [(s, (st[i + 1] if i + 1 < len(st) else n)) for i, s in enumerate(st)]


def _tr(v0, gap, h, purge=True):
    """Навчальні рядки відрізка, що починається з v0: [0; v0 − gap), з очищенням за горизонтом h."""
    e = v0 - gap
    if purge:
        e = min(e, v0 - h)
    assert not purge or e - 1 + h < v0
    return np.arange(0, e)


def parts_wf(a, test_share=TEST_SHARE_WF, gap=GAP_WF, h=H, with_blocks=True):
    """[(назва, train_idx, eval_idx)]: fold1..fold5, test (статичний — увесь тест), b1..bK (блоки перенавчання)."""
    n, ts, folds = bounds(a, test_share)
    out = []
    for i, (v0, v1) in enumerate(folds):
        out.append((f"fold{i + 1}", _tr(v0, gap, h), np.arange(v0, v1)))
    out.append(("test", _tr(ts, gap, h), np.arange(ts, n)))
    if with_blocks:
        for k, (s, e) in enumerate(blocks(a, test_share)):
            out.append((f"b{k + 1}", _tr(s, gap, h), np.arange(s, e)))
    return out
