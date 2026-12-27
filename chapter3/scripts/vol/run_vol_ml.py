"""Протокол v2.0: прогноз реалізованої волатильності класичними моделями, h = 5, 14, 21 (mlv.py).

Тест — останні 20 %, 5 валідаційних відрізків перед тестом, щорічне перенавчання на розширюваному вікні і статичний
варіант, буфер 301 рядок; ознаки без дробового диференціювання (prepv.features_v), z-оцінка за навчальною частиною,
обрізання ±10. Ціль: y = ln RV^(h) (targets.py; --target cc — доходності закриття, основна; pk — оцінка Паркінсона,
лише BTC-USD, описово).
Для кожної одиниці (актив, h, набір, модель): фіксований список конфігурацій (mlv.py); конфігурація обирається за
найменшою середньою QLIKE на 5 валідаційних відрізках (σ̂² = exp(ŷ + s²/2), s² — позавибіркове, mlv.fit_predict_s2)
і далі не змінюється; модель блоку b навчається на [0; s_b − 301) і прогнозує рядки блоку (test_wf.parquet); модель
першого блоку — увесь тест (test_static.parquet).
Тест — лише після фіксації протоколу v2.0 (wfv.require_lock); до того — --folds_only (лише 5 відрізків).
Вихід: <out>/<актив>/<h…|мітка>/<набір>/<модель>/{val_all.parquet, test_static.parquet, test_wf.parquet, done.json}.
Запуск: python scripts/vol/run_vol_ml.py --assets SPX [--hs 5,14,21] [--fs TE,TEC] [--models ...] [--folds_only]
        [--n_cfg_max N]
"""

import argparse, os, sys, time, datetime, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exp"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exp_d"))
sys.path.insert(0, HERE)
from r3 import load, columns, write_parquet, write_json, read_json_safe, log_error, single_instance, ROOT
import targets as T
from wfv import parts_v, require_lock, guard_parts, GAP_V, regime, lock_name

REGIME = regime()
from volm import qlike, mse_log
import mlv
from prepv import features_v

ap = argparse.ArgumentParser()
ap.add_argument("--assets", default="SPX,BTC,BRENT")
ap.add_argument("--hs", default="5,14,21")
ap.add_argument("--fs", default="TE,TEC")
ap.add_argument("--models", default=None)
ap.add_argument("--n_jobs", type=int, default=2)
ap.add_argument("--target", default="cc", choices=["cc", "pk"])
ap.add_argument("--gap", type=int, default=GAP_V)
ap.add_argument("--blocks", type=int, default=1)
ap.add_argument(
    "--folds_only",
    action="store_true",
    help="лише 5 валідаційних відрізків (пробні прогони і пілот до фіксації протоколу)",
)
ap.add_argument("--out", default=None)
ap.add_argument("--n_cfg_max", type=int, default=0, help="лише перші N конфігурацій (перевірка коду)")
ap.add_argument(
    "--fixed_cfg_from", default=None, help="без пошуку: конфігурація, обрана для цього набору ознак (абляція H8: TEC)"
)
A = ap.parse_args()
A.models = A.models or ",".join(mlv.MODELS_V)
A.out = A.out or os.path.join(ROOT, "results", {"cc": "vol_ml", "pk": "vol_ml_pk"}[A.target])
if not A.folds_only:
    require_lock("run_vol_ml.py")
if A.target == "pk":
    assert A.assets == "BTC", "ціль Паркінсона — лише BTC-USD"
ERR = os.path.join(A.out, "errors.txt")
n_err = 0


def save(path, a, ev, cols):
    """Запис прогнозу частини (рядки, дати і стовпці cols) у parquet."""
    X = load(a)[0]
    df = pd.DataFrame({"row": ev.astype(np.int32), "date": pd.to_datetime(X["date"].values[ev])})
    for k, v in cols.items():
        df[k] = v
    write_parquet(df, path)


def run_one(a, key, tgt, P, fs, Xr, valid, model):
    """tgt: (y, rv, h)."""
    odir = (
        os.path.join(A.out, a, key, fs, model)
        + (f"_n{A.n_cfg_max}" if A.n_cfg_max else "")
        + (f"_fix{A.fixed_cfg_from}" if A.fixed_cfg_from else "")
    )
    done = os.path.join(odir, "done.json")
    j = read_json_safe(done)
    if j is not None:
        assert bool(j.get("folds_only")) == A.folds_only, f"{odir}: наявний результат іншого режиму (folds_only)"
        assert (
            j.get("regime", "до фіксації") == REGIME
        ), f"{odir}: наявний результат іншого режиму ({j.get('regime', 'до фіксації')}) — використайте новий --out"
        return
    cfgs = mlv.sample_configs(model)
    if A.n_cfg_max:
        cfgs = cfgs[: A.n_cfg_max]
    if A.fixed_cfg_from:  # абляція: та сама конфігурація, що обрана для набору-джерела (без пошуку)
        src = read_json_safe(
            os.path.join(
                A.out, a, key, A.fixed_cfg_from, model + (f"_n{A.n_cfg_max}" if A.n_cfg_max else ""), "done.json"
            )
        )
        if src is None:
            raise RuntimeError(
                f"немає результату набору {A.fixed_cfg_from} для {a}/{key}/{model} — спершу основний розрахунок"
            )
        assert src["best_cfg"] == cfgs[src["best_cfg_id"]]
        src_id = int(src["best_cfg_id"])
        cfgs = [cfgs[src_id]]
    else:
        src_id = None
    os.makedirs(odir, exist_ok=True)
    t0 = time.time()
    y = tgt[0]

    def rows(tr, ev):
        assert valid[ev].all(), "рядки оцінювання з невизначеними ознаками"
        tr = tr[valid[tr] & np.isfinite(y[tr])]
        assert np.all(np.diff(tr) == 1), "навчальні рядки мають іти підряд (пропуски лише на початку вибірки)"
        return tr

    def fit(cfg, tr, ev_list):
        """Прогнози для кожного масиву рядків ev_list і s²."""
        pr, s2, _ = mlv.fit_predict_s2(model, cfg, Xr[tr], y[tr], [Xr[e] for e in ev_list], n_jobs=A.n_jobs)
        return pr, s2

    F = {n: (tr, ev) for n, tr, ev in P}
    folds = [n for n in F if n.startswith("fold")]
    bl = [n for n in F if n.startswith("b")]
    pf = [(n, rows(*F[n]), F[n][1]) for n in folds]
    crit = np.full((len(cfgs), len(folds)), np.nan)
    vals = []
    for ci, cfg in enumerate(cfgs):
        for k, (name, tr, ev) in enumerate(pf):
            (p,), s2 = fit(cfg, tr, [ev])
            crit[ci, k] = qlike(tgt[1][ev], T.to_var(p, s2))
            vals.append((ci, name, ev, p, s2))
    V = {
        "cfg": np.concatenate([np.full(len(e), c, np.int16) for c, _, e, _, _ in vals]),
        "part": np.concatenate([np.full(len(e), n) for _, n, e, _, _ in vals]),
        "row": np.concatenate([e for _, _, e, _, _ in vals]).astype(np.int32),
        "y": np.concatenate([y[e] for _, _, e, _, _ in vals]).astype(np.float64),
    }
    V["rv"] = np.concatenate([tgt[1][e] for _, _, e, _, _ in vals])
    V["yhat"] = np.concatenate([p for _, _, _, p, _ in vals])
    V["s2"] = np.concatenate([np.full(len(e), s) for _, _, e, _, s in vals])
    write_parquet(pd.DataFrame(V), os.path.join(odir, "val_all.parquet"))
    crit = np.where(
        np.isfinite(crit), crit, np.inf
    )  # непридатний прогноз на будь-якому відрізку — конфігурація не обирається
    best = int(np.argmin(crit.mean(1)))
    info = dict(
        asset=a,
        key=key,
        fs=fs,
        model=model,
        target=A.target,
        gap=GAP_A,
        folds_only=A.folds_only,
        fixed_cfg_from=A.fixed_cfg_from,
        fixed_src_cfg_id=src_id,
        regime=REGIME,
        prep="z",
        n_cfg=len(cfgs),
        best_cfg_id=best,
        best_cfg=cfgs[best],
        criterion="QLIKE (min)",
        val_crit_mean=float(np.nanmean(crit[best])),
        val_crit_folds=crit[best].tolist(),
        all_cfg_mean=np.nanmean(crit, 1).tolist(),
    )
    vb = [v for v in vals if v[0] == best]
    info["val_s2_folds"] = [float(v[4]) for v in vb]
    info["val_mse_log_folds"] = [mse_log(y[v[2]], v[3]) for v in vb]
    if not A.folds_only:
        guard_parts(P, a, allow_test=True)
        tr_s, ev_s = F["test"]
        tr_s = rows(tr_s, ev_s)
        (ps,), s2s = fit(cfgs[best], tr_s, [ev_s])

        def cols(ev, p, s2):
            return {"y": y[ev], "rv": tgt[1][ev], "yhat": p, "s2": np.full(len(ev), s2), "sig2": T.to_var(p, s2)}

        save(os.path.join(odir, "test_static.parquet"), a, ev_s, cols(ev_s, ps, s2s))
        info_b = []
        if bl:
            out = []
            for k, n in enumerate(bl):
                tr, ev = F[n]
                if k == 0:
                    assert np.array_equal(rows(tr, ev), tr_s) and ev[0] == ev_s[0]
                    p, s2, ntr = ps[: len(ev)], s2s, len(tr_s)
                else:
                    tr = rows(tr, ev)
                    (p,), s2 = fit(cfgs[best], tr, [ev])
                    ntr = len(tr)
                c = cols(ev, p, s2)
                c["block"] = np.full(len(ev), k + 1, np.int16)
                out.append(pd.DataFrame({"row": ev, **c}))
                info_b.append(dict(block=n, start=int(ev[0]), end=int(ev[-1]) + 1, n_train=int(ntr), s2=float(s2)))
            D = pd.concat(out, ignore_index=True)
            assert np.array_equal(D.row.values, ev_s), "блоки мають покривати весь тест"
            save(os.path.join(odir, "test_wf.parquet"), a, ev_s, {k: D[k].values for k in D.columns if k != "row"})
        info.update(test_start=int(ev_s[0]), n_train_static=int(len(tr_s)), s2_static=float(s2s), blocks=info_b)
    info["seconds"] = round(time.time() - t0, 1)
    write_json(info, done)
    print(
        f"{a}/{key}/{fs}/{model}: конфігурація {best} з {len(cfgs)}, валідація {info['val_crit_mean']:.4f}"
        + ("" if A.folds_only else f", блоків {len(info['blocks'])}")
        + f", {info['seconds']} с",
        flush=True,
    )


for a in A.assets.split(","):
    single_instance(lock_name("volml", A.out, a))
    Xd = features_v(a)
    GAP_A = A.gap
    print(
        f"==== старт {datetime.datetime.now().isoformat(timespec='seconds')}: прогноз волатильності, {a}; "
        f"буфер {GAP_A}, {'лише валідаційні відрізки' if A.folds_only else 'валідація + тест'}",
        flush=True,
    )
    keys = [
        ((f"pk_h{h}" if A.target == "pk" else f"h{h}"), (*T.target(a, h, A.target), h))
        for h in map(int, A.hs.split(","))
    ]
    for key, tgt in keys:
        P = parts_v(a, GAP_A, with_blocks=bool(A.blocks), folds_only=A.folds_only)
        guard_parts(P, a, allow_test=not A.folds_only)
        for fs in A.fs.split(","):
            cols = columns(a, fs)
            Xr = Xd[cols].values.astype(np.float64)
            valid = ~np.isnan(Xr).any(1)
            for model in A.models.split(","):
                try:
                    run_one(a, key, tgt, P, fs, Xr, valid, model)
                except SystemExit:
                    raise
                except Exception:
                    n_err += 1
                    log_error(ERR, f"{a} {key} {fs} {model}")
                    print(f"ПОМИЛКА: {a} {key} {fs} {model} — подробиці в {ERR}; розрахунок продовжується", flush=True)
    print(
        f"==== {datetime.datetime.now().isoformat(timespec='seconds')}: {a} — готово"
        + (f"; помилок {n_err}" if n_err else ""),
        flush=True,
    )
sys.exit(1 if n_err else 0)
