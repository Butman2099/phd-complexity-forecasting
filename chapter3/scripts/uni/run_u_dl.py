"""Протокол v3.0: глибинні мережі для обох задач за єдиною схемою (uni.py): 4 гібридні (LSTM-FCN, GRU-FCN, MACNN із
сигмоїдою, TapNet) і 5 еталонних (FCN, ResNet, InceptionTime, RNN, GRU — лише T + E + C).

  --task dir — класифікація напряму (dlu.train_predict_cls; мітки FH / TB / TS горизонту h; рання зупинка за ROC-AUC);
  --task vol — регресія ln RV^(h) (dlv.train_predict_reg; рання зупинка за QLIKE). Для h ≤ 21 тотожно vol/run_vol_dl.py
               протоколу v2.0; за протоколом v3.0 цим кодом рахуються h = 42, 63.
Ознаки без дробового диференціювання, z-оцінка за навчальною частиною відрізка або блоку, обрізання ±10, вхід L = 30;
проміжок внутрішньої перевірки max(21, h) + 30 прикладів. Налаштування: сітка 2 × 2 (dlv.GRID) на 5 валідаційних
відрізках, зерно 0; критерій — найбільша середня ROC-AUC (напрям; відрізки, де одного з класів менше 10 рядків, не
входять — uni.fold_defined) або найменша середня QLIKE (волатильність). Остаточні моделі — обрана конфігурація для
кожного річного блоку b (навчання на [0; s_b − 301)) з 3 зернами; модель першого блоку прогнозує ще й увесь тест
(статичний варіант). Ансамбль зерен — в аналізі (ana_u).
Напрям: навчальні приклади — рядки з мітками ±1 (стандартизація — за всіма навчальними рядками з ознаками); прогноз —
для всіх рядків частини оцінювання.
Абляція H8 (--phases ablation): для напряму — найкраща гібридна мережа кожного «актив × розмітка» за валідацією (h = 14,
T + E + C) з її конфігурацією без пошуку; набори T + E + група, T + E + C без групи, T + E; 5 відрізків (зерно 0) і
блоки (3 зерна).
Без фіксації протоколу v3.0 (uni.require_lock_u) — лише --folds_only (фаза tune на 5 відрізках).
Вихід: <out>/<task>/<актив>/<FH_h14 | h42 …>/<набір>/<мережа>/{cfg<k>_fold<i>_s<з>, cfg<k>_b<j>_s<з>,
cfg<k>_static_s<з>}.parquet, _hist.csv, best.json.
Запуск: python scripts/uni/run_u_dl.py --task dir [--hs 14] [--labels FH,TB,TS] [--archs ...] [--assets ...]
        [--fs TE,TEC] [--folds_only]
"""

import argparse, os, sys, time, datetime, numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uni as U
from r3 import (
    load,
    columns,
    auc,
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
from volm import qlike
import dl, dlv, dlu
from wf import blocks
from prepv import features_v

REGIME = U.regime_u()

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True, choices=U.TASKS)
ap.add_argument("--archs", default=",".join(dlv.HYB4))
ap.add_argument("--assets", default="SPX,BTC,BRENT")
ap.add_argument("--hs", default=None)
ap.add_argument("--labels", default="FH,TB,TS")
ap.add_argument("--fs", default="TE,TEC")
ap.add_argument("--device", default="auto")
ap.add_argument("--phases", default="tune,final")
ap.add_argument("--out", default=os.path.join(ROOT, "results", "u3", "dl"))
ap.add_argument("--blocks", type=int, default=1)
ap.add_argument("--max_epochs", type=int, default=dl.MAX_EPOCHS, help="лише для пробних прогонів")
ap.add_argument("--folds_only", action="store_true")
ap.add_argument("--folds", default="1,2,3,4,5")
ap.add_argument("--cfgs", default="0,1,2,3")
ap.add_argument("--tune_seeds", default="0")
ap.add_argument("--threads", type=int, default=0)
A = ap.parse_args()
DIR = A.task == "dir"
A.hs = A.hs or ("14,5,21,42,63" if DIR else "42,63")
FOLDS = [f"fold{k}" for k in map(int, A.folds.split(","))]
CFGS = list(map(int, A.cfgs.split(",")))
TSEEDS = list(map(int, A.tune_seeds.split(",")))
FULL_TUNE = FOLDS == [f"fold{k}" for k in range(1, 6)] and CFGS == [0, 1, 2, 3] and TSEEDS == [0]
if A.folds_only:
    A.phases = "tune"
if not A.folds_only:
    U.require_lock_u("run_u_dl.py")  # без фіксації — лише 5 валідаційних відрізків (огляд коду, п. 2)
OUT = os.path.join(A.out, A.task)
single_instance(U.lock_name("udl", OUT, A.archs))
dev = ("cuda" if torch.cuda.is_available() else "cpu") if A.device == "auto" else A.device
if dev == "cuda" and not torch.cuda.is_available():
    raise SystemExit(
        "run_u_dl.py: вказано --device cuda, але відеокарта недоступна — розрахунок не запускається (повторна перевірка коду, п. 3)"
    )
MAX_CONSEC_ERR = 20
n_consec = [0]
torch.set_num_threads(A.threads or (min(4, max(1, (os.cpu_count() or 2) // 2)) if dev == "cpu" else 2))
print(
    f"==== старт {datetime.datetime.now().isoformat(timespec='seconds')}: протокол v3.0, {'напрям' if DIR else 'волатильність'}, мережі {A.archs}; "
    f"горизонти {A.hs}; {'лише валідаційні відрізки' if A.folds_only else 'валідація + тест'}; режим «{REGIME}»; пристрій:",
    dev,
    torch.cuda.get_device_name(0) if dev == "cuda" else f"{torch.get_num_threads()} потоків",
    flush=True,
)
ERR = os.path.join(OUT, "errors.txt")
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


def prepared(a, fs, h, part):
    """Масштабування за навчальною частиною відрізка / блоку горизонту h; тензори (n, L, p) — на вимогу."""
    key = (a, fs, h)
    if key not in _P:
        if len(_P) >= 2:
            _P.pop(next(iter(_P)))
        Xr = features(a)[columns(a, fs)].values.astype(np.float64)
        ok = ~np.isnan(Xr).any(1)
        d = {}
        P = U.parts_u(a, h, with_blocks=bool(A.blocks), folds_only=A.folds_only)
        U.guard_parts(P, a, allow_test=not A.folds_only)
        for name, tr, ev in P:
            assert ok[ev[0] - L_SEQ + 1 : ev[-1] + 1].all(), "вікна рядків оцінювання зачіпають невизначені ознаки"
            tr = tr[ok[tr]]
            mu, sd = scale_fit(Xr[tr])
            d[name] = (mu, sd, tr, ev)
        _P[key] = (Xr, d)
    Xr, d = _P[key]
    mu, sd, tr, ev = d[part]
    Xs = scale_apply(np.nan_to_num(Xr, nan=0.0), mu, sd)
    Str, itr = sequences(Xs, tr)
    Sev, iev = sequences(Xs, ev)
    assert np.all(np.diff(itr) == 1)
    return Str, itr, Sev, iev


def _df(a, h, kind, iev, pred, s2, ci, seed, part, info, nf):
    """Таблиця прогнозу однієї частини (рядки, дати, ціль, прогноз, службові стовпці)."""
    y, rv = U.target_u(a, A.task, h, kind)
    X0 = load(a)[0]
    df = pd.DataFrame({"row": iev.astype(np.int32), "date": pd.to_datetime(X0["date"].values[iev]), "y": y[iev]})
    if DIR:
        df["p"] = np.asarray(pred, np.float64)
    else:
        df["rv"] = rv[iev]
        df["yhat"] = np.asarray(pred, np.float64)
        df["s2"] = s2
        df["sig2"] = T.to_var(pred, s2)
    for k, v in dict(
        cfg=ci, seed=seed, part=part, n_features=nf, max_epochs=A.max_epochs, regime=REGIME, h=h, label=kind or ""
    ).items():
        df[k] = v
    for k, v in info.items():
        df[k] = v
    return df


def odir(a, h, kind, fs, arch, tag=""):
    """Каталог результатів мережі."""
    return os.path.join(OUT, a, U.key_u(A.task, h, kind), fs, arch + tag)


def unit(a, h, kind, fs, arch, ci, part, seed, tag=""):
    """Одне навчання мережі (конфігурація, частина, зерно) з контрольною точкою у файлі."""
    od = odir(a, h, kind, fs, arch, tag)
    path = os.path.join(od, f"cfg{ci}_{part}_s{seed}.parquet")
    st_path = os.path.join(od, f"cfg{ci}_static_s{seed}.parquet") if part == "b1" else None
    d = read_parquet_safe(path)
    if d is not None and (st_path is None or read_parquet_safe(st_path) is not None):
        if d["regime"].iloc[0] != REGIME or int(d["max_epochs"].iloc[0]) != A.max_epochs:
            raise SystemExit(f"{path}: наявний результат іншого режиму — використайте новий --out")
        return d
    y, rv = U.target_u(a, A.task, h, kind)
    try:
        Str, itr, Sev, iev = prepared(a, fs, h, part)
        Xp = [Sev]
        if st_path:
            Sst, ist = prepared(a, fs, h, "test")[2:]
            assert ist[0] == iev[0]
            Xp.append(Sst)
        gap = U.inner_gap_dl(h)
        if DIR:
            keep = np.isfinite(y[itr]) & (y[itr] != 0)
            ps, info = dlu.train_predict_cls(
                arch, dlv.GRID[ci], Str[keep], y[itr][keep], Xp, seed=seed, device=dev, gap=gap, max_epochs=A.max_epochs
            )
            s2 = None
            cols_h = ["epoch", "train_loss", "val_loss", "val_auc", "val_pred_sd", "lr"]
        else:
            assert np.isfinite(y[itr]).all(), "навчальні рядки без цілі"
            ps, s2, info = dlv.train_predict_reg(
                arch, dlv.GRID[ci], Str, y[itr], rv[itr], Xp, seed=seed, device=dev, gap=gap, max_epochs=A.max_epochs
            )
            cols_h = ["epoch", "train_loss", "val_mse_log", "val_qlike", "s2", "val_pred_sd", "lr"]
        hist = info.pop("hist")
        info["inner_gap"] = gap
        if st_path:
            write_parquet(_df(a, h, kind, ist, ps[1], s2, ci, seed, "static", info, Str.shape[2]), st_path)
        write_parquet(_df(a, h, kind, iev, ps[0], s2, ci, seed, part, info, Str.shape[2]), path)
        pd.DataFrame(hist, columns=cols_h).to_csv(path.replace(".parquet", "_hist.csv"), index=False)
    except SystemExit:
        raise
    except Exception:
        n_err[0] += 1
        log_error(ERR, f"{a} {A.task} h{h} {kind} {fs} {arch}{tag} cfg{ci} {part} s{seed}")
        n_consec[0] += 1
        if n_consec[0] >= MAX_CONSEC_ERR:
            raise SystemExit(
                f"{MAX_CONSEC_ERR} навчань поспіль з помилкою — зупинка (ймовірно, збій відеокарти або середовища); подробиці в {ERR}"
            )
        print(
            f"ПОМИЛКА: {a} {A.task} h{h} {kind} {fs} {arch}{tag} cfg{ci} {part} s{seed} — подробиці в {ERR}; розрахунок продовжується",
            flush=True,
        )
        if dev == "cuda":
            torch.cuda.empty_cache()
        return None
    n_done[0] += 1
    n_consec[0] = 0
    crit_s = (
        f"ROC-AUC вн. {info['best_inner_auc']:.3f}" if DIR else f"QLIKE вн. {info['best_inner_qlike']:.4f}, s² {s2:.3f}"
    )
    print(
        f"[{n_done[0]}] {a} {U.key_u(A.task, h, kind)} {fs} {arch}{tag} cfg{ci} {part} s{seed}: навчальних {info['n_train'] + info['n_inner']}, "
        f"епох {info['epochs']} (найкраща {info['best_epoch']}), {crit_s}, {info['seconds']} с; минуло {(time.time() - t_start) / 60:.1f} хв",
        flush=True,
    )
    return read_parquet_safe(path)


def fold_score(x, a, h, kind):
    """Критерій відрізка: ROC-AUC (напрям) або QLIKE (волатильність); None — відрізок не входить (напрям,
    uni.fold_defined)."""
    if DIR:
        if not U.fold_defined(x.y.values):
            return None
        v = auc(x.y.values, x.p.values)
        return -v if np.isfinite(v) else np.inf
    return qlike(x.rv.values, x.sig2.values)


def read_best(path):
    """best.json лише поточного режиму (фіксація v3.0, ті самі max_epochs); інакше — зупинка (огляд коду, п. 1)."""
    j = read_json_safe(path)
    if j is not None and (j.get("regime") != REGIME or j.get("max_epochs") != A.max_epochs):
        raise SystemExit(
            f"{path}: вибір конфігурації іншого режиму ({j.get('regime')}, max_epochs {j.get('max_epochs')}) — використайте новий --out"
        )
    return j


def best_cfg(a, h, kind, fs, arch):
    """Обрана на валідації конфігурація мережі (best.json) або None, якщо налаштування не завершено."""
    f = os.path.join(odir(a, h, kind, fs, arch), "best.json")
    j = read_json_safe(f)
    if j is not None and FULL_TUNE:
        assert (
            j.get("regime") == REGIME and j.get("max_epochs") == A.max_epochs
        ), f"{f}: іншого режиму — використайте новий --out"
        return j["best_cfg_id"]
    s = {}
    used = None
    for ci in CFGS:
        for seed in TSEEDS:
            r = [unit(a, h, kind, fs, arch, ci, fo, seed) for fo in FOLDS]
            if seed != 0:
                continue
            if any(x is None for x in r):
                s[ci] = np.nan
                continue
            sc = [fold_score(x, a, h, kind) for x in r]
            ok = [v is not None for v in sc]
            used = [fo for fo, o in zip(FOLDS, ok) if o]
            s[ci] = float(np.mean([v for v in sc if v is not None])) if any(ok) else np.nan
    if FULL_TUNE and used is not None and not used:
        n_err[0] += 1
        log_error(ERR, f"{a} {U.key_u(A.task, h, kind)} {fs} {arch}: жоден відрізок не має обох класів")
        print(
            f"ПОМИЛКА: {a} {U.key_u(A.task, h, kind)} {fs} {arch}: жоден валідаційний відрізок не має обох класів (≥ 10 рядків)",
            flush=True,
        )
        return None
    if not FULL_TUNE or not np.isfinite(list(s.values())).all():
        return None  # вибір — лише за повною сіткою (усі 4 × 5 навчань)
    b = int(min(s, key=lambda k: s[k]))
    write_json(
        dict(
            best_cfg_id=b,
            grid=dlv.GRID,
            mean_val=[(-s[k] if DIR else s[k]) for k in range(4)],
            criterion="ROC-AUC (max)" if DIR else "QLIKE (min)",
            folds_used=used,
            gap=U.GAP_U,
            inner_gap=U.inner_gap_dl(h),
            regime=REGIME,
            max_epochs=A.max_epochs,
            task=A.task,
            h=h,
            label=kind,
        ),
        f,
    )
    return b


kinds = A.labels.split(",") if DIR else [None]
for h in map(int, A.hs.split(",")):
    assert h in U.HS_U
    for kind in kinds:
        for arch in A.archs.split(","):
            for a in A.assets.split(","):
                fin = [f"b{k + 1}" for k in range(len(blocks(a)))] if A.blocks else ["test"]
                for fs in A.fs.split(","):
                    if arch in dlv.REF5 and fs != "TEC":
                        continue  # еталонні — лише T + E + C
                    b = (
                        best_cfg(a, h, kind, fs, arch)
                        if "tune" in A.phases
                        else read_best(os.path.join(odir(a, h, kind, fs, arch), "best.json"))
                    )
                    if isinstance(b, dict):
                        b = b["best_cfg_id"]
                    if b is None or "final" not in A.phases:
                        continue
                    for part in fin:
                        for s in (0, 1, 2):
                            unit(a, h, kind, fs, arch, b, part, s)
ABL_SETS = [f"TE+{f}" for f in ("ENT", "MF", "RQA", "NVG")] + [f"TEC-{f}" for f in ("ENT", "MF", "RQA", "NVG")] + ["TE"]
if "ablation" in A.phases:
    assert DIR, "абляція гібридних для волатильності — протокол v2.0 (h = 14)"
    for kind in kinds:
        for a in A.assets.split(","):
            sc = {}
            for arch in dlv.HYB4:
                j = read_best(os.path.join(odir(a, 14, kind, "TEC", arch), "best.json"))
                if j is not None:
                    sc[arch] = (max(j["mean_val"]), int(j["best_cfg_id"]))
            if len(sc) < len(dlv.HYB4):
                n_err[0] += 1
                log_error(ERR, f"абляція {a} {kind}: налаштування гібридних не завершено")
                print(
                    f"ПОМИЛКА: абляція {a} {kind}: налаштування гібридних (h = 14, T + E + C) не завершено — пропущено",
                    flush=True,
                )
                continue
            arch = max(sc, key=lambda k: sc[k][0])
            c = sc[arch][1]
            write_json(
                dict(asset=a, label=kind, best_hybrid=arch, cfg=c, val_auc={k: v[0] for k, v in sc.items()}),
                os.path.join(OUT, a, U.key_u("dir", 14, kind), "ablation_choice.json"),
            )
            fin = [f"b{k + 1}" for k in range(len(blocks(a)))]
            for fs in ABL_SETS:
                for fo in [f"fold{k}" for k in range(1, 6)]:
                    unit(a, 14, kind, fs, arch, c, fo, 0, "_fixTEC")
                for part in fin:
                    for s_ in (0, 1, 2):
                        unit(a, 14, kind, fs, arch, c, part, s_, "_fixTEC")
print(
    f"==== {datetime.datetime.now().isoformat(timespec='seconds')}: готово — {n_done[0]} навчань за {round((time.time() - t_start) / 60, 1)} хв"
    + (f"; помилок: {n_err[0]} (див. {ERR})" if n_err[0] else ""),
    flush=True,
)
sys.exit(1 if n_err[0] else 0)
