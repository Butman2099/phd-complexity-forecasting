"""Протокол v3.0: послідовність етапів одного вікна розрахунку на ПК (run_pc.bat u3) з одним блокуванням на все вікно.

Повторний запуск run_pc.bat u3, поки вікно ще працює, не запускає другої копії: нове вікно бачить блокування і
закривається. Етапи виконуються по черзі в порядку протоколу (розд. 10); помилка етапу записується в журнал вікна і не
зупиняє наступних етапів, крім зупинки мережевих етапів через недоступну відеокарту.
  --window cpu --asset A — напрям: класичні (7 моделей, 5 горизонтів, 3 розмітки) → абляція; волатильність: класичні
                           (6 моделей v2.0 — h = 42, 63; градієнтний бустинг — 5 горизонтів) → абляція;
  --window gpu           — мережі: напрям h = 14 (гібридні → еталонні → абляція гібридних) → волатильність h = 42, 63
                           (гібридні → еталонні) → напрям h = 5, 21 → напрям h = 42, 63; --device cuda.
--dry_run — лише показати етапи (нічого не обчислює і не блокує).
Запуск (з run_pc.bat): python -u scripts/uni/run_u_window.py --window cpu --asset SPX
"""

import argparse, os, sys, subprocess, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uni as U
from r3 import single_instance, ROOT

ABL = "TE+ENT,TE+MF,TE+RQA,TE+NVG,TEC-ENT,TEC-MF,TEC-RQA,TEC-NVG,TE"
REF = "FCN,ResNet,InceptionTime,RNN,GRU"


def stages(window, asset=None):
    """Етапи вікна розрахунку (команди) у порядку протоколу."""
    ml = os.path.join("scripts", "uni", "run_u_ml.py")
    dl = os.path.join("scripts", "uni", "run_u_dl.py")
    if window == "cpu":
        return [
            [ml, "--task", "dir", "--assets", asset],
            [ml, "--task", "dir", "--assets", asset, "--fs", ABL, "--fixed_cfg_from", "TEC"],
            [ml, "--task", "vol", "--assets", asset],
            [ml, "--task", "vol", "--assets", asset, "--fs", ABL, "--fixed_cfg_from", "TEC"],
        ]
    c = ["--device", "cuda"]
    return [
        [dl, "--task", "dir", "--hs", "14"] + c,
        [dl, "--task", "dir", "--hs", "14", "--archs", REF, "--fs", "TEC"] + c,
        [dl, "--task", "dir", "--hs", "14", "--phases", "ablation"] + c,
        [dl, "--task", "vol", "--hs", "42,63"] + c,
        [dl, "--task", "vol", "--hs", "42,63", "--archs", REF, "--fs", "TEC"] + c,
        [dl, "--task", "dir", "--hs", "5,21"] + c,
        [dl, "--task", "dir", "--hs", "5,21", "--archs", REF, "--fs", "TEC"] + c,
        [dl, "--task", "dir", "--hs", "42,63"] + c,
        [dl, "--task", "dir", "--hs", "42,63", "--archs", REF, "--fs", "TEC"] + c,
    ]


def main():
    """Виконання етапів вікна з одним блокуванням на все вікно."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", required=True, choices=["cpu", "gpu"])
    ap.add_argument("--asset", choices=["SPX", "BTC", "BRENT"])
    ap.add_argument("--dry_run", action="store_true")
    A = ap.parse_args()
    if A.window == "cpu" and not A.asset:
        ap.error("--window cpu потребує --asset")
    S = stages(A.window, A.asset)
    if A.dry_run:
        for i, st in enumerate(S, 1):
            print(f"{i}. python -u {' '.join(st)}")
        return 0
    U.require_lock_u("run_u_window.py")
    single_instance(f"u3_window_{A.window}_{A.asset or 'all'}")
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    print(
        f"==== {datetime.datetime.now().isoformat(timespec='seconds')}: вікно {A.window} {A.asset or ''} — {len(S)} етапів; режим «{U.regime_u()}»",
        flush=True,
    )
    rc_all = 0
    for i, st in enumerate(S, 1):
        print(f"==== етап {i} з {len(S)}: {' '.join(st)}", flush=True)
        rc = subprocess.call([sys.executable, "-u"] + st, cwd=ROOT, env=env)
        print(
            f"==== етап {i} завершено, код {rc}"
            + ("" if rc == 0 else " — є помилки (див. errors.txt); вікно продовжує наступний етап"),
            flush=True,
        )
        rc_all = rc_all or rc
    print(
        f"==== {datetime.datetime.now().isoformat(timespec='seconds')}: вікно {A.window} {A.asset or ''} — усі етапи виконано"
        + ("" if rc_all == 0 else " (з помилками)"),
        flush=True,
    )
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
