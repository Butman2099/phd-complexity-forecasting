"""Перевірка відсутності зазирання в майбутнє: ознаки, обчислені на рядах, обрізаних на даті T0, мають збігатися з
ознаками повних рядів для всіх дат ≤ T0 (технічні, екзогенні, дробове диференціювання).

Вихід: check/leak_check.txt.
Запуск: python scripts/check/leak_check.py
"""

import sys, importlib.util, numpy as np, pandas as pd, json, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts")
from common import *

spec = importlib.util.spec_from_file_location("f20", "scripts/20_features.py")
src = open("scripts/20_features.py", encoding="utf-8").read().split("\nrows = []")[0]
ns = {"__name__": "f20"}
exec(compile(src, "20_features.py", "exec"), ns)
M = pd.read_csv("features/ffd_meta.csv")
out = []
for a in ASSETS:
    for T0 in (["2005-06-15", "2016-03-01"] if a != "BTC" else ["2019-06-14", "2022-11-08"]):
        full_c = ns["CLOSE"][a]
        d_full = full_c.index
        Tf, _ = ns["technical"](full_c)
        Ef, _ = ns["exogenous"](a, d_full)
        # обрізання всіх джерел на T0
        C0 = {k: v[v.index <= T0] for k, v in ns["CLOSE"].items()}
        E0 = ns["EXO"][ns["EXO"].index <= T0]
        saveC, saveE = ns["CLOSE"], ns["EXO"]
        ns["CLOSE"], ns["EXO"] = C0, E0
        Tt, _ = ns["technical"](C0[a])
        Et, _ = ns["exogenous"](a, C0[a].index)
        ns["CLOSE"], ns["EXO"] = saveC, saveE
        idx = Tt.index
        dT = (Tf.loc[idx] - Tt).abs().max().max()
        dE = (Ef.set_index(d_full).loc[idx] - Et.set_index(idx)).abs().max().max()
        nanT = int((Tf.loc[idx].isna() != Tt.isna()).sum().sum())
        nanE = int((Ef.set_index(d_full).loc[idx].isna() != Et.set_index(idx).isna()).sum().sum())
        # контроль чутливості перевірки: ознака із зазиранням на 1 день має бути виявлена
        bad_full = full_c.shift(-1) / full_c
        bad_tr = C0[a].shift(-1) / C0[a]
        ctrl = int((bad_full.loc[idx].isna() != bad_tr.isna()).sum())
        # дробове диференціювання ознак з d > 0
        dF = 0.0
        for r in M[(M.asset == a) & (M.d > 0)].itertuples():
            src_full = (
                pd.concat([Tf, Ef.set_index(d_full)], axis=1)[r.feature] if r.feature in list(Tf) + list(Ef) else None
            )
            if src_full is None:
                continue
            yf, _ = ffd(src_full.values, r.d)
            yt, _ = ffd(src_full.loc[idx].values, r.d)
            m = ~np.isnan(yt)
            dF = max(dF, float(np.nanmax(np.abs(yf[: len(idx)][m] - yt[m]))) if m.any() else 0.0)
        out.append(
            f"{a} T0 = {T0}: макс. |різниця| технічні {dT:.2e}, екзогенні {dE:.2e}, FFD {dF:.2e}; розбіжностей у пропусках {nanT} / {nanE}; контрольна ознака із зазиранням виявлена: {ctrl > 0}"
        )
        print(out[-1], flush=True)
open("check/leak_check.txt", "w").write("\n".join(out) + "\n")
