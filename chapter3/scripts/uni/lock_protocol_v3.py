"""Фіксація протоколу v3.0: контрольні суми SHA-256 протоколу, коду і вхідних даних → protocol/protocol_lock_v3.json.

Фіксація — один раз, до будь-якого обчислення тесту за v3.0; повторний запуск без --amend зупиняється.
Зміна після фіксації: --amend "причина" додає запис amendments з новими сумами змінених файлів (сума null — файл
вилучено); попередні суми зберігаються. uni.require_lock_u звіряє поточний код з останніми сумами.
Фіксуються також файли протоколу v2.0 (scripts/vol і спільні модулі), бо код v3.0 їх імпортує.
Запуск: python scripts/uni/lock_protocol_v3.py [--amend "…"]
"""

import hashlib, json, os, sys, glob, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("R3_ROOT", os.path.dirname(os.path.dirname(HERE)))
LOCK = os.path.join(R, "protocol", "protocol_lock_v3.json")


def h(p):
    """Контрольна сума SHA-256 файла."""
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def files():
    """Файли, які фіксує протокол v3.0 (протоколи, код, дані)."""
    pats = [
        "protocol/Протокол_експерименту_розділ_3_v3.md",
        "protocol/Протокол_експерименту_розділ_3_v2.md",
        "scripts/uni/*.py",
        "scripts/vol/*.py",
        "scripts/exp/r3.py",
        "scripts/exp/ml.py",
        "scripts/exp/dl.py",
        "scripts/exp/run_dl_macnn_sigmoid.py",
        "scripts/exp_d/wf.py",
        "scripts/ana/ana.py",
        "scripts/check/check_u.py",
        "scripts/check/check_u_pc.py",
        "scripts/check/check_vol_*.py",
        "labels/u3/*_labels_u.parquet",
        "labels/u3/calibration_u.csv",
        "labels/*_labels.parquet",
        "features/*_X.parquet",
        "features/*_raw.parquet",
        "features/ffd_meta.csv",
        "data/ohlc_*.parquet",
        "folds/*_folds.json",
        "folds/test_events_core.csv",
        "requirements_r3.txt",
    ]
    out = []
    for p in pats:
        out += glob.glob(os.path.join(R, p))
    return sorted(set(out))


cur = {os.path.relpath(f, R).replace("\\", "/"): h(f) for f in files()}
assert "protocol/Протокол_експерименту_розділ_3_v3.md" in cur, "немає файла протоколу v3.0"
if "--amend" in sys.argv:
    assert os.path.exists(LOCK), "протокол v3.0 ще не зафіксовано"
    L = json.load(open(LOCK, encoding="utf-8"))
    last = dict(L["sha256"])
    for am in L.get("amendments", []):
        last.update(am["sha256"])
    ch = {k: v for k, v in cur.items() if last.get(k) != v}
    ch.update(
        {k: None for k, v in last.items() if v is not None and k not in cur and k.startswith(("scripts/", "protocol/"))}
    )  # вилучені файли
    L.setdefault("amendments", []).append(
        dict(
            at=datetime.datetime.now().isoformat(timespec="seconds"),
            reason=sys.argv[sys.argv.index("--amend") + 1],
            sha256=ch,
        )
    )
    json.dump(L, open(LOCK, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("змінено файлів:", len(ch), list(ch))
else:
    if os.path.exists(LOCK):
        sys.exit("протокол v3.0 уже зафіксовано — зміни лише через --amend")
    lock = dict(
        fixed_at=datetime.datetime.now().isoformat(timespec="seconds"),
        note="Протокол v3.0 (єдина схема для прогнозу напряму і реалізованої волатильності; h = 5, 14, 21, 42, 63) зафіксовано до "
        "обчислення тесту за v3.0; пробні прогони і пілот — лише на валідаційних відрізках.",
        sha256=cur,
    )
    json.dump(lock, open(LOCK, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(len(cur), "файлів зафіксовано →", os.path.relpath(LOCK, R))
