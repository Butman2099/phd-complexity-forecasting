"""Кількість параметрів дев'яти глибинних мереж для двох задач і двох наборів ознак (табл. 3.4 підрозділу 3.1).

Мережі будуються так само, як у розрахунку (exp/dl.py: build_net — класифікація, вихід Linear(·, 2); vol/dlv.py:
build_net_reg — регресія, вихід Linear(·, 1)), для входу з L = 30 днів і p ознак: T + E і T + E + C кожного активу
(features/feature_list.csv). Dropout перед вихідним шаром параметрів не має, тож на кількість не впливає.
Вихід: analysis/u3/ch31_params.json — для кожної мережі список [актив, p, параметрів (напрям), параметрів
                                      (волатильність)].
Запуск: python scripts/54_net_params.py
"""

import os, sys, json

R = os.environ.setdefault("R3_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(R, "scripts", p) for p in ("exp", "vol", "uni")]
import pandas as pd
import dl, dlv
from r3 import L_SEQ

F = pd.read_csv(os.path.join(R, "features", "feature_list.csv"))
out = {}
for arch in dlv.HYB4 + dlv.REF5:
    out[arch] = []
    for a in ["SPX", "BTC", "BRENT"]:
        for groups in (("T", "E"), ("T", "E", "C")):
            p = int(((F.asset == a) & F.group.isin(groups)).sum())
            n_dir = sum(x.numel() for x in dl.build_net(arch, p, L_SEQ, 0).parameters())
            n_vol = sum(x.numel() for x in dlv.build_net_reg(arch, p, L_SEQ, 0).parameters())
            out[arch].append([a, p, n_dir, n_vol])
    print(arch, out[arch])
os.makedirs(os.path.join(R, "analysis", "u3"), exist_ok=True)
json.dump(out, open(os.path.join(R, "analysis", "u3", "ch31_params.json"), "w"))
