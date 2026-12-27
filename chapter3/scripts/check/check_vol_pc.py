"""Протокол v2.0: перевірка середовища ПК перед розрахунком прогнозу волатильності (тест не обчислюється).

  1. Протокол зафіксовано, контрольні суми коду, протоколу й даних збігаються (wfv.require_lock);
  2. глибинна мережа (LSTM-FCN, конфігурація 0, 5-й відрізок, зерно 0) на відеокарті: навчання завершується, прогноз
     скінченний і не сталий.
Вихід: results/vol_pc_check (лише валідація); код повернення 0 — усе гаразд.
Запуск: python scripts/check/check_vol_pc.py [--no_dl]
"""

import os, sys, subprocess, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
VOL = os.path.join(os.path.dirname(HERE), "vol")
sys.path.insert(0, VOL)
from targets import ROOT
import volm as V
from wfv import require_lock

OUT = os.path.join(ROOT, "results", "vol_pc_check")
PY = sys.executable
bad = []


def ok(c, msg):
    print(("OK   " if c else "ПОМИЛКА ") + msg, flush=True)
    if not c:
        bad.append(msg)


def run(*args):
    r = subprocess.call([PY, "-u", *args])
    ok(r == 0, f"запуск {os.path.basename(args[0])} {' '.join(args[1:])} (код {r})")
    return r == 0


L = require_lock("check_vol_pc.py")
ok(True, f"протокол v2.0 зафіксовано {L['fixed_at']}, хеші збігаються")

# 2. глибинна мережа на GPU
if "--no_dl" not in sys.argv:
    try:
        import torch

        cuda = torch.cuda.is_available()
    except Exception:
        cuda = False
    ok(
        cuda,
        (
            "PyTorch бачить GPU (CUDA)"
            if cuda
            else "PyTorch не бачить GPU — глибинні моделі рахувалися б на CPU (≈ у 5–10 разів довше)"
        ),
    )
    od = os.path.join(OUT, "dl")
    if run(
        os.path.join(VOL, "run_vol_dl.py"),
        "--folds_only",
        "--phases",
        "tune",
        "--archs",
        "LSTMFCN",
        "--assets",
        "SPX",
        "--hs",
        "14",
        "--fs",
        "TEC",
        "--folds",
        "5",
        "--cfgs",
        "0",
        "--tune_seeds",
        "0",
        "--out",
        od,
    ):
        c = pd.read_parquet(os.path.join(od, "SPX", "h14", "TEC", "LSTMFCN", "cfg0_fold5_s0.parquet"))
        fin = bool(np.isfinite(c.yhat).all() and np.isfinite(c.sig2).all() and (c.sig2 > 0).all())
        sd = float(np.std(c.yhat))
        ok(
            fin and sd > 1e-3,
            f"LSTM-FCN (5-й відрізок): прогноз скінченний, sd(ŷ) = {sd:.3f}; епох {int(c.epochs.iloc[0])}, "
            f"{float(c.seconds.iloc[0]):.0f} с; QLIKE {V.qlike(c.rv, c.sig2):.3f}",
        )

print("ПІДСУМОК: " + ("OK" if not bad else f"ПОМИЛКИ — {len(bad)}"), flush=True)
sys.exit(1 if bad else 0)
