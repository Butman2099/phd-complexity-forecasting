"""Протокол v3.0: перевірка середовища ПК перед розрахунком (run_pc.bat u3_check і на початку u3).

  1. Протокол v3.0 зафіксовано, контрольні суми коду й даних збігаються (uni.require_lock_u), протокол v2.0 — теж
     (wfv.require_lock).
  2. check_u.py без перевірки на витік (її виконано до фіксації): частини, мітки, відтворення результатів v2.0 на цьому
     ПК новим кодом (k-NN, бази, GRU-FCN на процесорі).
  3. Пробне навчання на відеокарті: LSTM-FCN, напрям, BTC-USD, TB, h = 63, 5-й відрізок, 1 епоха (лише валідація,
     тимчасовий каталог).
Вихід: results/logs/check_u_pc.txt (дописується). Код виходу ≠ 0 — розрахунок не запускати.
Запуск: python scripts/check/check_u_pc.py [--skip_lock] [--no_dl]
"""

import os, sys, subprocess, tempfile, shutil, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
SCR = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SCR, "uni"))
import uni as U

ENV = dict(os.environ)
ENV["PYTHONIOENCODING"] = "utf-8"
from wfv import require_lock

ROOT = U.ROOT
PY = sys.executable
LOG = os.path.join(ROOT, "results", "logs", "check_u_pc.txt")
os.makedirs(os.path.dirname(LOG), exist_ok=True)


def log(s):
    print(s, flush=True)
    open(LOG, "a", encoding="utf-8").write(s + "\n")


log(f"==== {datetime.datetime.now().isoformat(timespec='seconds')}: перевірка середовища, протокол v3.0")
if "--skip_lock" not in sys.argv:
    U.require_lock_u("check_u_pc.py")
    require_lock("check_u_pc.py")
    log("OK — фіксація v3.0 і v2.0, хеші збігаються")
r = subprocess.run(
    [PY, "scripts/check/check_u.py", "--skip_leak"] + (["--skip_dl"] if "--no_dl" in sys.argv else []),
    cwd=ROOT,
    env=ENV,
    capture_output=True,
    text=True,
    encoding="utf-8",
    errors="replace",
)
log(r.stdout[-6000:])
if r.returncode != 0:
    log(r.stderr[-3000:])
    log("ПОМИЛКА — check_u.py не пройдено; розрахунок не запускати")
    sys.exit(1)
if "--no_dl" not in sys.argv:
    import torch

    if not torch.cuda.is_available():
        log("ПОМИЛКА — відеокарта недоступна (torch.cuda.is_available() = False)")
        sys.exit(1)
    tmp = tempfile.mkdtemp(prefix="check_u_pc_", dir=os.path.join(ROOT, "results"))
    try:
        r = subprocess.run(
            [
                PY,
                "scripts/uni/run_u_dl.py",
                "--task",
                "dir",
                "--assets",
                "BTC",
                "--hs",
                "63",
                "--labels",
                "TB",
                "--archs",
                "LSTMFCN",
                "--fs",
                "TEC",
                "--folds_only",
                "--folds",
                "5",
                "--cfgs",
                "0",
                "--max_epochs",
                "1",
                "--device",
                "cuda",
                "--out",
                tmp,
            ],
            cwd=ROOT,
            env=ENV,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        log(r.stdout[-1500:])
        if r.returncode != 0:
            log(r.stderr[-3000:])
            log("ПОМИЛКА — пробне навчання на відеокарті")
            sys.exit(1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log("OK — пробне навчання на відеокарті")
log("Усі перевірки середовища пройдено — можна запускати розрахунок.")
