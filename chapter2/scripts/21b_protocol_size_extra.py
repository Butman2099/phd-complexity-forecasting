"""Повторна оцінка розміру тесту циклічного зсуву на синтетичних індикаторах з більшою кількістю повторень.

Дисертація: підрозділ 2.1 (частка хибних відхилень тесту циклічного зсуву 3,5–6,3 % замість номінальних 5 %);
протокол валідації, табл. П.1 (числа в дужках).
Доповнює 21_protocol_sim.py для правильної нульової гіпотези (δ = 0): моделі MA і MA+RW, 400 повторень для BTC-USD
і 200 для S&P 500 і Brent, 999 зсувів, реальні календарі подій і спокійних точок відліку.
Вхід: data/series_*.csv, events/catalog_*.csv. Вихід: validation/protocol_sim_size_extra.csv.
Запуск: python scripts/21b_protocol_size_extra.py
"""

import importlib.util, numpy as np, pandas as pd, sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('vl', R / 'scripts' / '20_validation_lib.py')
vl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vl)
A, M = vl.load_catalog()
H = 60
rng = np.random.default_rng(11)
out = []
for a in ['BTC', 'SPX', 'BRENT']:
    n = vl.n_rows(a)
    w = vl.W[a]
    ev = M[(M.asset == a) & M.eligible].i0.values.astype(int)
    calm = np.flatnonzero(vl.calm_mask(a, H, A, M, n))
    offs = vl.shift_offsets(n, 999, min_shift=w + H, seed=8)
    NREP = 400 if a == 'BTC' else 200
    for model in ['MA', 'MA+RW']:
        rs = 0
        for k in range(NREP):
            I = pd.Series(rng.standard_normal(n + w)).rolling(w).mean().values[w:]
            if model == 'MA+RW':
                I = I + np.cumsum(rng.standard_normal(n)) * (0.2 / np.sqrt(w))
            # Пропуск 2(n + w) випадкових чисел: у первинному розрахунку з цього потоку моделювалися ще два контрольні
            # ряди
            # (перевірка, яка до дисертації не увійшла); пропуск зберігає послідовність і відтворює наведені частки.
            rng.standard_normal(2 * (n + w))
            d = vl.delta_series(I, H)
            rs += vl.two_sided_p(vl.auc(d[ev], d[calm]), vl.shift_null(d, {'g': ev}, calm, offs)['g']) < 0.05
        out.append(dict(asset=a, model=model, nrep=NREP, reject_shift=rs / NREP))
        print(out[-1], flush=True)
pd.DataFrame(out).to_csv(R / 'validation' / 'protocol_sim_size_extra.csv', index=False)
