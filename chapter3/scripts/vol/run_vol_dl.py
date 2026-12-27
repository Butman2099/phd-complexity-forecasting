"""Протокол v2.0: прогноз реалізованої волатильності глибинними мережами, h = 5, 14, 21 (гібридні LSTM-FCN, GRU-FCN,
MACNN із сигмоїдою, TapNet і еталонні мережі з регресійним виходом, dlv.py).

Ознаки без дробового диференціювання, z-оцінка за навчальною частиною відрізка або блоку, обрізання ±10, вхід L = 30,
буфер 301. Налаштування: сітка 2 × 2 (dlv.GRID) на 5 валідаційних відрізках, зерно 0, критерій — найменша середня
QLIKE; остаточні моделі — обрана конфігурація для кожного блоку b (навчальні рядки [0; s_b − 301)) з 3 зернами; модель
першого блоку прогнозує ще й увесь тест (статичний варіант). Ансамбль зерен (в аналізі): σ̂² — середнє σ̂²_s,
ŷ — середнє ŷ_s.
Тест — лише після фіксації протоколу v2.0 (wfv.require_lock); до того — --folds_only (фаза tune).
Порядок: h (14 → 5 → 21) → архітектура → актив → набір; контрольні точки — кожне навчання окремим файлом.
Вихід: <out>/<актив>/h<h>/<набір>/<архітектура>/{cfg<k>_fold<i>_s<зерно>, cfg<k>_b<j>_s<зерно>,
cfg<k>_static_s<зерно>}.parquet (row, date, y, rv, yhat, s2, sig2, …), _hist.csv, best.json.
Запуск: python scripts/vol/run_vol_dl.py [--hs 14,5,21] [--archs ...] [--assets ...] [--fs TE,TEC] [--device auto]
        [--folds_only]
"""

import argparse, os, sys, time, datetime, numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exp"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exp_d"))
sys.path.insert(0, HERE)
from r3 import (
    load,
    columns,
    scale_fit,
    scale_apply,
    sequences,
    write_parquet,
    write_json,
    read_parquet_safe,
    read_json_safe,
    log_error,
    single_instance,
    ROOT,
    L_SEQ,
)
import targets as T
from wfv import parts_v, require_lock, guard_parts, GAP_V, regime, lock_name

REGIME = regime()
from volm import qlike
import dl, dlv
from dlv import HYB4, train_predict_reg
from prepv import features_v

ap = argparse.ArgumentParser()
ap.add_argument("--archs", default=",".join(HYB4))
ap.add_argument("--assets", default="SPX,BTC,BRENT")
ap.add_argument("--hs", default="14,5,21")
ap.add_argument("--fs", default="TE,TEC")
ap.add_argument("--device", default="auto")
ap.add_argument("--phases", default="tune,final")
ap.add_argument("--out", default=os.path.join(ROOT, "results", "vol_dl"))
ap.add_argument("--gap", type=int, default=GAP_V)
ap.add_argument("--blocks", type=int, default=1)
ap.add_argument("--max_epochs", type=int, default=dl.MAX_EPOCHS, help="лише для пробних прогонів")
ap.add_argument(
    "--folds_only", action="store_true", help="лише налаштування на валідаційних відрізках (до фіксації протоколу)"
)
ap.add_argument("--folds", default="1,2,3,4,5")
ap.add_argument("--cfgs", default="0,1,2,3")
ap.add_argument("--tune_seeds", default="0")
ap.add_argument("--threads", type=int, default=0, help="потоки PyTorch на процесорі (0 — як у run_dl_wf.py)")
A = ap.parse_args()
GRID = dlv.GRID
FOLDS = [f"fold{k}" for k in map(int, A.folds.split(","))]
CFGS = list(map(int, A.cfgs.split(",")))
TSEEDS = list(map(int, A.tune_seeds.split(",")))
FULL_TUNE = FOLDS == [f"fold{k}" for k in range(1, 6)] and CFGS == [0, 1, 2, 3] and TSEEDS == [0]
if A.folds_only:
    A.phases = "tune"
if "final" in A.phases or "ablation" in A.phases:
    require_lock("run_vol_dl.py")
single_instance(lock_name("voldl", A.out, A.archs))
dev = ("cuda" if torch.cuda.is_available() else "cpu") if A.device == "auto" else A.device
torch.set_num_threads(A.threads or (min(4, max(1, (os.cpu_count() or 2) // 2)) if dev == "cpu" else 2))
print(
    f"==== старт {datetime.datetime.now().isoformat(timespec='seconds')}: прогноз волатильності, глибинні моделі; буфер {A.gap}; "
    f"{'лише валідаційні відрізки' if A.folds_only else 'валідація + тест'}; пристрій:",
    dev,
    torch.cuda.get_device_name(0) if dev == "cuda" else f"{torch.get_num_threads()} потоків",
    flush=True,
)
ERR = os.path.join(A.out, "errors.txt")
n_err = [0]
n_done = [0]
t_start = time.time()

_X = {}


def features(a):
    """Ознаки активу (кеш на два активи)."""
    if a not in _X:
        if len(_X) >= 2:
            _X.pop(next(iter(_X)))
        _X[a] = features_v(a)
    return _X[a]


_P = {}


def prepared(a, fs, part):
    """Масштабування за навчальною частиною відрізка / блоку; тензори (n, L, p) — на вимогу."""
    key = (a, fs)
    if key not in _P:
        if len(_P) >= 2:
            _P.pop(next(iter(_P)))
        Xr = features(a)[columns(a, fs)].values.astype(np.float64)
        ok = ~np.isnan(Xr).any(1)
        d = {}
        P = parts_v(a, A.gap, with_blocks=bool(A.blocks), folds_only=A.folds_only)
        guard_parts(P, a, allow_test=not A.folds_only)
        for name, tr, ev in P:
            assert ok[ev[0] - L_SEQ + 1 : ev[-1] + 1].all(), "вікна рядків оцінювання зачіпають невизначені ознаки"
            tr = tr[ok[tr]]
            mu, sd = scale_fit(Xr[tr])
            d[name] = ((lambda X, mu=mu, sd=sd: scale_apply(X, mu, sd)), tr, ev)
        _P[key] = (Xr, d)
    Xr, d = _P[key]
    f, tr, ev = d[part]
    Xs = f(np.nan_to_num(Xr, nan=0.0))
    Str, itr = sequences(Xs, tr)
    Sev, iev = sequences(Xs, ev)
    assert np.all(np.diff(itr) == 1)
    return Str, itr, Sev, iev


def _df(a, h, iev, yhat, s2, ci, seed, part, info, nf):
    """Таблиця прогнозу однієї частини (рядки, дати, ціль, ŷ, s², σ̂², службові стовпці)."""
    y, rv = T.target(a, h)
    X0 = load(a)[0]
    df = pd.DataFrame(
        {
            "row": iev.astype(np.int32),
            "date": pd.to_datetime(X0["date"].values[iev]),
            "y": y[iev],
            "rv": rv[iev],
            "yhat": np.asarray(yhat, np.float64),
            "s2": s2,
            "sig2": T.to_var(yhat, s2),
            "cfg": ci,
            "seed": seed,
            "part": part,
            "n_features": nf,
            "max_epochs": A.max_epochs,
            "regime": REGIME,
            "grid": "v2",
        }
    )
    for k, v in info.items():
        df[k] = v
    return df


def unit(a, h, fs, arch, ci, part, seed, tag=""):
    """Одне навчання. Частина b1 (перший блок) прогнозує ще й увесь тест — файл cfg<k>_static_s<зерно>."""
    od = os.path.join(A.out, a, f"h{h}", fs, arch + tag)
    path = os.path.join(od, f"cfg{ci}_{part}_s{seed}.parquet")
    st_path = os.path.join(od, f"cfg{ci}_static_s{seed}.parquet") if part == "b1" else None
    d = read_parquet_safe(path)
    if d is not None and (st_path is None or read_parquet_safe(st_path) is not None):
        rg = d["regime"].iloc[0] if "regime" in d else "до фіксації"
        me = int(d["max_epochs"].iloc[0]) if "max_epochs" in d else None
        gr = d["grid"].iloc[0] if "grid" in d else "v1"
        if rg != REGIME or (me is not None and me != A.max_epochs) or gr != "v2":
            raise SystemExit(
                f"{path}: наявний результат іншого режиму ({rg}, max_epochs {me}) — використайте новий --out"
            )
        return d
    y, rv = T.target(a, h)
    try:
        Str, itr, Sev, iev = prepared(a, fs, part)
        keep = np.isfinite(y[itr])
        assert keep.all(), "навчальні рядки без цілі"
        Xp = [Sev]
        if st_path:
            Sst, ist = prepared(a, fs, "test")[2:]
            assert ist[0] == iev[0]
            Xp.append(Sst)
        ps, s2, info = train_predict_reg(
            arch, GRID[ci], Str, y[itr], rv[itr], Xp, seed=seed, device=dev, max_epochs=A.max_epochs
        )
        hist = info.pop("hist")
        if st_path:
            write_parquet(_df(a, h, ist, ps[1], s2, ci, seed, "static", info, Str.shape[2]), st_path)
        write_parquet(_df(a, h, iev, ps[0], s2, ci, seed, part, info, Str.shape[2]), path)
        pd.DataFrame(
            hist, columns=["epoch", "train_loss", "val_mse_log", "val_qlike", "s2", "val_pred_sd", "lr"]
        ).to_csv(path.replace(".parquet", "_hist.csv"), index=False)
    except SystemExit:
        raise
    except Exception:
        n_err[0] += 1
        log_error(ERR, f"{a} h{h} {fs} {arch} cfg{ci} {part} s{seed}")
        print(
            f"ПОМИЛКА: {a} h{h} {fs} {arch} cfg{ci} {part} s{seed} — подробиці в {ERR}; розрахунок продовжується",
            flush=True,
        )
        if dev == "cuda":
            torch.cuda.empty_cache()
        return None
    n_done[0] += 1
    print(
        f"[{n_done[0]}] {a} h{h} {fs} {arch} cfg{ci} {part} s{seed}: навчальних {info['n_train'] + info['n_inner']}, епох {info['epochs']} "
        f"(найкраща {info['best_epoch']}), QLIKE вн. {info['best_inner_qlike']:.4f}, s² {s2:.3f}, {info['seconds']} с; "
        f"минуло {(time.time() - t_start) / 60:.1f} хв",
        flush=True,
    )
    return read_parquet_safe(path)


def best_cfg(a, h, fs, arch):
    """Обрана на валідації конфігурація мережі (best.json) або None, якщо налаштування не завершено."""
    f = os.path.join(A.out, a, f"h{h}", fs, arch, "best.json")
    j = read_json_safe(f)
    if j is not None and FULL_TUNE:
        assert (
            j.get("regime") == REGIME and j.get("max_epochs") == A.max_epochs and j.get("grid_id", "v1") == "v2"
        ), f"{f}: іншого режиму — використайте новий --out"
        return j["best_cfg_id"]
    s = {}
    for ci in CFGS:
        for seed in TSEEDS:
            r = [unit(a, h, fs, arch, ci, fo, seed) for fo in FOLDS]
            if seed == 0:
                s[ci] = (
                    np.nan
                    if any(x is None for x in r)
                    else float(np.mean([qlike(x.rv.values, x.sig2.values) for x in r]))
                )
    if not FULL_TUNE or not np.isfinite(list(s.values())).all():
        return None  # вибір — лише за повною сіткою (усі 4 × 5 навчань)
    b = int(min(s, key=lambda k: s[k]))
    write_json(
        dict(
            best_cfg_id=b,
            grid=GRID,
            mean_val_qlike=[s[k] for k in range(4)],
            gap=A.gap,
            criterion="QLIKE (min)",
            regime=REGIME,
            max_epochs=A.max_epochs,
            grid_id="v2",
        ),
        f,
    )
    return b


for h in map(int, A.hs.split(",")):
    for arch in A.archs.split(","):
        for a in A.assets.split(","):
            from wf import blocks

            fin = [f"b{k + 1}" for k in range(len(blocks(a)))] if A.blocks else ["test"]
            for fs in A.fs.split(","):
                b = (
                    best_cfg(a, h, fs, arch)
                    if "tune" in A.phases
                    else read_json_safe(os.path.join(A.out, a, f"h{h}", fs, arch, "best.json"))
                )
                if isinstance(b, dict):
                    b = b["best_cfg_id"]
                if b is None or "final" not in A.phases:
                    continue
                for part in fin:
                    for s in (0, 1, 2):
                        unit(a, h, fs, arch, b, part, s)
# абляція H8: найкраща гібридна модель активу за валідацією (h = 14, T + E + C), її конфігурація без пошуку;
# набори T + E + група, T + E + C без групи і T + E (база H8 з конфігурацією T + E + C); 5 відрізків (зерно 0) і блоки
# (3 зерна)
ABL_SETS = [f"TE+{f}" for f in ("ENT", "MF", "RQA", "NVG")] + [f"TEC-{f}" for f in ("ENT", "MF", "RQA", "NVG")] + ["TE"]
if "ablation" in A.phases:
    from wf import blocks

    for a in A.assets.split(","):
        sc = {}
        for arch in HYB4:
            j = read_json_safe(os.path.join(A.out, a, "h14", "TEC", arch, "best.json"))
            if j is not None:
                sc[arch] = (min(j["mean_val_qlike"]), int(j["best_cfg_id"]))
        if len(sc) < len(HYB4):
            print(f"абляція {a}: налаштування гібридних (h = 14, T + E + C) не завершено — пропущено", flush=True)
            continue
        arch = min(sc, key=lambda k: sc[k][0])
        c = sc[arch][1]
        write_json(
            dict(asset=a, best_hybrid=arch, cfg=c, val_qlike={k: v[0] for k, v in sc.items()}),
            os.path.join(A.out, a, "h14", f"ablation_choice.json"),
        )
        fin = [f"b{k + 1}" for k in range(len(blocks(a)))]
        for fs in ABL_SETS:
            for fo in [f"fold{k}" for k in range(1, 6)]:
                unit(a, 14, fs, arch, c, fo, 0, "_fixTEC")
            for part in fin:
                for s_ in (0, 1, 2):
                    unit(a, 14, fs, arch, c, part, s_, "_fixTEC")
print(
    f"==== {datetime.datetime.now().isoformat(timespec='seconds')}: готово — {n_done[0]} навчань за {round((time.time() - t_start) / 60, 1)} хв"
    + (f"; помилок: {n_err[0]} (див. {ERR})" if n_err[0] else ""),
    flush=True,
)
sys.exit(1 if n_err[0] else 0)
