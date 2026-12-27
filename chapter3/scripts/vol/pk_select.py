"""Протокол v2.0: розрахунок для перевірки з ціллю Паркінсона (формула (3.12); лише BTC-USD, описово, поза сім'ями
поправок; аналіз — ana_u/a45_parkinson.py, табл. Е.7).

Для кожного h = 5 / 14 / 21 — найкраща класична модель за валідацією на основній цілі (T + E + C; середня QLIKE за
5 відрізками, val_crit_mean у done.json основного розрахунку) → run_vol_ml.py --target pk (повний пошук конфігурації на
5 відрізках); HAR — run_base_vol.py --target pk --bases HAR.
Вихід: results/vol_ml_pk/pk_choice.json і прогнози в results/vol_ml_pk, results/vol_base_pk.
Запуск: python scripts/vol/pk_select.py
"""

import os, sys, json, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exp"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exp_d"))
sys.path.insert(0, HERE)
from targets import ROOT
from mlv import MODELS_V
from wfv import require_lock, regime

require_lock("pk_select.py")
REG = regime()
SRC = os.path.join(ROOT, "results", "vol_ml")
OUT = os.path.join(ROOT, "results", "vol_ml_pk")
HS = (5, 14, 21)
choice = {}
for h in HS:
    sc = {}
    for m in MODELS_V:
        f = os.path.join(SRC, "BTC", f"h{h}", "TEC", m, "done.json")
        j = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else None
        if j is None or j.get("folds_only") or j.get("regime") != REG or "blocks" not in j:
            sys.exit(
                f"pk_select.py: немає завершеного основного результату {os.path.relpath(f, ROOT)} — спершу класичні для BTC-USD"
            )
        sc[m] = float(j["val_crit_mean"])
    best = min(sc, key=sc.get)
    choice[h] = dict(model=best, val_qlike_main_target=sc)
    print(
        f"BTC-USD h = {h}: найкраща класична за валідацією (основна ціль, T + E + C) — {best} (QLIKE {sc[best]:.4f})",
        flush=True,
    )
os.makedirs(OUT, exist_ok=True)
json.dump(
    dict(
        regime=REG,
        criterion="min val_crit_mean (QLIKE, основна ціль, T + E + C, 5 відрізків)",
        choice={str(k): v for k, v in choice.items()},
    ),
    open(os.path.join(OUT, "pk_choice.json"), "w", encoding="utf-8"),
    ensure_ascii=False,
    indent=1,
)
rc = subprocess.call(
    [sys.executable, "-u", os.path.join(HERE, "run_base_vol.py"), "--target", "pk", "--assets", "BTC", "--bases", "HAR"]
)
for h in HS:
    rc = (
        subprocess.call(
            [
                sys.executable,
                "-u",
                os.path.join(HERE, "run_vol_ml.py"),
                "--target",
                "pk",
                "--assets",
                "BTC",
                "--hs",
                str(h),
                "--fs",
                "TEC",
                "--models",
                choice[h]["model"],
            ]
        )
        or rc
    )
print("Паркінсон: готово" + ("" if rc == 0 else f" з помилками (код {rc})"), flush=True)
sys.exit(rc)
