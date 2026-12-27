"""Протокол v3.0: класичні моделі для обох задач за єдиною схемою (uni.py).

  --task dir — прогноз напряму: 6 класифікаторів (exp/ml.py: LR, Ridge, SGD, kNN, RF, GP; фіксовані списки
               конфігурацій) і градієнтний бустинг (uni/mlu.py); мітки FH / TB / TS горизонту h (labels/u3, правило 25
               %);
               конфігурація — за найбільшою середньою ROC-AUC на 5 валідаційних відрізках; стандартизація — за всіма
               навчальними рядками з ознаками, рядки з нейтральними (0) і невизначеними мітками відкидаються після неї;
  --task vol — прогноз ln RV^(h): 6 регресорів (vol/mlv.py) і градієнтний бустинг, вибір за найменшою середньою QLIKE,
               σ̂² = exp(ŷ + s²/2), s² — на внутрішній перевірці з проміжком max(21, h). Для h ≤ 21 тотожно
               vol/run_vol_ml.py протоколу v2.0 (перевіряє check/check_u.py); за протоколом v3.0 цим кодом рахуються
               h = 42, 63 для шести моделей v2.0 і всі п'ять горизонтів для градієнтного бустингу.
Конфігурація обирається один раз; модель блоку b навчається на [0; s_b − 301) і прогнозує рядки блоку (test_wf.parquet);
модель першого блоку — увесь тест (test_static.parquet). --fixed_cfg_from TEC — абляція H8 без пошуку.
Тест — лише після фіксації протоколу v3.0 (uni.require_lock_u); до того — --folds_only.
Вихід: <out>/<task>/<актив>/<FH_h14 | h42 …>/<набір>/<модель>/{val_all.parquet, test_static.parquet, test_wf.parquet,
done.json}.
Запуск: python scripts/uni/run_u_ml.py --task dir --assets SPX [--hs 5,14,21,42,63] [--labels FH,TB,TS] [--fs TE,TEC]
        [--models ...] [--folds_only]
"""

import argparse, os, sys, time, datetime, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uni as U
from r3 import (
    load,
    columns,
    auc,
    scale_fit,
    scale_apply,
    write_parquet,
    write_json,
    read_json_safe,
    log_error,
    single_instance,
    ROOT,
)
import targets as T
from volm import qlike, mse_log
import mlv, ml as MLC, mlu
from prepv import features_v

REGIME = U.regime_u()
ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True, choices=U.TASKS)
ap.add_argument("--assets", default="SPX,BTC,BRENT")
ap.add_argument("--hs", default=None)
ap.add_argument("--labels", default="FH,TB,TS")
ap.add_argument("--fs", default="TE,TEC")
ap.add_argument("--models", default=None)
ap.add_argument("--n_jobs", type=int, default=2)
ap.add_argument("--blocks", type=int, default=1)
ap.add_argument("--folds_only", action="store_true")
ap.add_argument("--out", default=os.path.join(ROOT, "results", "u3", "ml"))
ap.add_argument("--n_cfg_max", type=int, default=0)
ap.add_argument(
    "--fixed_cfg_from", default=None, help="абляція H8: конфігурація, обрана для цього набору (TEC), без пошуку"
)
ap.add_argument(
    "--recompute_v2",
    action="store_true",
    help="лише з --folds_only (перевірка відтворення v2.0): 6 моделей v2.0 і для h ≤ 21",
)
A = ap.parse_args()
if A.recompute_v2 and (
    not A.folds_only or os.path.abspath(A.out) == os.path.abspath(os.path.join(ROOT, "results", "u3", "ml"))
):
    ap.error("--recompute_v2 — лише з --folds_only і окремим --out (перевірка відтворення v2.0)")
DIR = A.task == "dir"
A.hs = A.hs or "5,14,21,42,63"
MODELS = (MLC.MODELS if DIR else mlv.MODELS_V) + [mlu.NAME]  # доповнення № 1: градієнтний бустинг (mlu.py)
V2_MODELS = set(mlv.MODELS_V)  # волатильність h ≤ 21 для цих моделей — результати v2.0 (не перераховуються)
A.models = A.models or ",".join(MODELS)
if not A.folds_only:
    U.require_lock_u("run_u_ml.py")
OUT = os.path.join(A.out, A.task)
ERR = os.path.join(OUT, "errors.txt")
n_err = 0


def save(path, a, ev, cols):
    """Запис прогнозу частини (рядки, дати і стовпці cols) у parquet."""
    X = load(a)[0]
    df = pd.DataFrame({"row": ev.astype(np.int32), "date": pd.to_datetime(X["date"].values[ev])})
    for k, v in cols.items():
        df[k] = v
    write_parquet(df, path)


def run_one(a, h, kind, P, fs, Xr, valid, model):
    """Одна одиниця (актив, горизонт, розмітка, набір, модель): вибір конфігурації, блоки тесту, статична модель."""
    key = U.key_u(A.task, h, kind)
    y, rv = U.target_u(a, A.task, h, kind)
    odir = (
        os.path.join(OUT, a, key, fs, model)
        + (f"_n{A.n_cfg_max}" if A.n_cfg_max else "")
        + (f"_fix{A.fixed_cfg_from}" if A.fixed_cfg_from else "")
    )
    done = os.path.join(odir, "done.json")
    j = read_json_safe(done)
    if j is not None:
        if (
            bool(j.get("folds_only")) != A.folds_only or j.get("regime") != REGIME
        ):  # зупинка, а не помилка одиниці (повторна перевірка коду, п. 2)
            raise SystemExit(
                f"{odir}: наявний результат іншого режиму ({j.get('regime')}, folds_only = {j.get('folds_only')}) — використайте новий --out"
            )
        return
    cfgs = (
        mlu.sample_configs() if model == mlu.NAME else (MLC.sample_configs(model) if DIR else mlv.sample_configs(model))
    )
    if A.n_cfg_max:
        cfgs = cfgs[: A.n_cfg_max]
    if A.fixed_cfg_from:
        src = read_json_safe(
            os.path.join(
                OUT, a, key, A.fixed_cfg_from, model + (f"_n{A.n_cfg_max}" if A.n_cfg_max else ""), "done.json"
            )
        )
        if src is None:
            raise RuntimeError(
                f"немає результату набору {A.fixed_cfg_from} для {a}/{key}/{model} — спершу основний розрахунок"
            )
        if src.get("regime") != REGIME or bool(src.get("folds_only")) != A.folds_only:
            raise SystemExit(
                f"{a}/{key}/{model}: результат набору {A.fixed_cfg_from} іншого режиму ({src.get('regime')}) — абляція не запускається"
            )
        assert src["best_cfg"] == cfgs[src["best_cfg_id"]]
        src_id = int(src["best_cfg_id"])
        cfgs = [cfgs[src_id]]
    else:
        src_id = None
    os.makedirs(odir, exist_ok=True)
    t0 = time.time()

    def rows(tr, ev):
        assert valid[ev].all(), "рядки оцінювання з невизначеними ознаками"
        if DIR:
            return tr[valid[tr]]
        tr = tr[valid[tr] & np.isfinite(y[tr])]
        assert np.all(np.diff(tr) == 1), "навчальні рядки мають іти підряд (пропуски лише на початку вибірки)"
        return tr

    def fit(cfg, tr, ev_list):
        if DIR:
            mu, sd = scale_fit(Xr[tr])
            keep = np.isfinite(y[tr]) & (y[tr] != 0)
            Xt, Xe = scale_apply(Xr[tr], mu, sd)[keep], [scale_apply(Xr[e], mu, sd) for e in ev_list]
            if model == mlu.NAME:
                return mlu.fit_predict_cls(cfg, Xt, y[tr][keep], Xe, n_jobs=A.n_jobs), None
            return MLC.fit_predict(model, cfg, Xt, y[tr][keep], Xe, n_jobs=A.n_jobs), None
        if model == mlu.NAME:
            pr, s2, _ = mlu.fit_predict_s2(
                cfg, Xr[tr], y[tr], [Xr[e] for e in ev_list], n_jobs=A.n_jobs, inner_gap=U.inner_gap_ml(h)
            )
            return pr, s2
        pr, s2, _ = mlv.fit_predict_s2(
            model, cfg, Xr[tr], y[tr], [Xr[e] for e in ev_list], n_jobs=A.n_jobs, inner_gap=U.inner_gap_ml(h)
        )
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
            if DIR:
                crit[ci, k] = -auc(y[ev], p)
                vals.append((ci, name, ev, p, np.nan))
            else:
                crit[ci, k] = qlike(rv[ev], T.to_var(p, s2))
                vals.append((ci, name, ev, p, s2))
    V = {
        "cfg": np.concatenate([np.full(len(e), c, np.int16) for c, _, e, _, _ in vals]),
        "part": np.concatenate([np.full(len(e), n) for _, n, e, _, _ in vals]),
        "row": np.concatenate([e for _, _, e, _, _ in vals]).astype(np.int32),
        "y": np.concatenate([y[e] for _, _, e, _, _ in vals]).astype(np.float32 if DIR else np.float64),
    }
    if DIR:
        V["p"] = np.concatenate([p for _, _, _, p, _ in vals]).astype(np.float64)
    else:
        V["rv"] = np.concatenate([rv[e] for _, _, e, _, _ in vals])
        V["yhat"] = np.concatenate([p for _, _, _, p, _ in vals])
        V["s2"] = np.concatenate([np.full(len(e), s) for _, _, e, _, s in vals])
    write_parquet(pd.DataFrame(V), os.path.join(odir, "val_all.parquet"))
    fold_ok = np.array([U.fold_defined(y[F[n][1]]) for n in folds]) if DIR else np.ones(len(folds), bool)
    if not fold_ok.any():
        raise RuntimeError("жоден валідаційний відрізок не має обох класів (≥ 10 рядків кожного)")
    crit = np.where(np.isfinite(crit), crit, np.inf)[:, fold_ok]  # непридатний прогноз — конфігурація не обирається
    if not np.isfinite(crit.mean(1)).any():
        raise RuntimeError("жодна конфігурація не дала придатного прогнозу на всіх відрізках — одиниця не обирається")
    best = int(np.argmin(crit.mean(1)))
    info = dict(
        asset=a,
        task=A.task,
        h=h,
        hh=U.hh(h),
        label=kind,
        key=key,
        fs=fs,
        model=model,
        gap=U.GAP_U,
        folds_only=A.folds_only,
        fixed_cfg_from=A.fixed_cfg_from,
        fixed_src_cfg_id=src_id,
        regime=REGIME,
        n_cfg=len(cfgs),
        best_cfg_id=best,
        best_cfg=cfgs[best],
        criterion="ROC-AUC (max)" if DIR else "QLIKE (min)",
        inner_gap=None if DIR else U.inner_gap_ml(h),
        val_crit_mean=float(-np.nanmean(crit[best]) if DIR else np.nanmean(crit[best])),
        val_crit_folds=(-crit[best] if DIR else crit[best]).tolist(),
        all_cfg_mean=(-np.nanmean(crit, 1) if DIR else np.nanmean(crit, 1)).tolist(),
        fold_eval_n=[int(len(F[n][1])) for n in folds],
        folds_used=[n for n, ok in zip(folds, fold_ok) if ok],
    )
    if not DIR:
        vb = [v for v in vals if v[0] == best]
        info["val_s2_folds"] = [float(v[4]) for v in vb]
        info["val_mse_log_folds"] = [mse_log(y[v[2]], v[3]) for v in vb]
    if not A.folds_only:
        U.guard_parts(P, a, allow_test=True)
        tr_s, ev_s = F["test"]
        tr_s = rows(tr_s, ev_s)
        (ps,), s2s = fit(cfgs[best], tr_s, [ev_s])

        def cols(ev, p, s2):
            if DIR:
                return {"y": y[ev].astype(np.float32), "p": np.asarray(p, np.float64)}
            return {"y": y[ev], "rv": rv[ev], "yhat": p, "s2": np.full(len(ev), s2), "sig2": T.to_var(p, s2)}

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
                info_b.append(
                    dict(
                        block=n, start=int(ev[0]), end=int(ev[-1]) + 1, n_train=int(ntr), s2=None if DIR else float(s2)
                    )
                )
            D = pd.concat(out, ignore_index=True)
            assert np.array_equal(D.row.values, ev_s), "блоки мають покривати весь тест"
            save(os.path.join(odir, "test_wf.parquet"), a, ev_s, {k: D[k].values for k in D.columns if k != "row"})
        info.update(
            test_start=int(ev_s[0]), n_train_static=int(len(tr_s)), s2_static=None if DIR else float(s2s), blocks=info_b
        )
    info["seconds"] = round(time.time() - t0, 1)
    write_json(info, done)
    print(
        f"{a}/{A.task}/{key}/{fs}/{model}: конфігурація {best} з {len(cfgs)}, валідація {info['val_crit_mean']:.4f}"
        + ("" if A.folds_only else f", блоків {len(info['blocks'])}")
        + f", {info['seconds']} с",
        flush=True,
    )


for a in A.assets.split(","):
    single_instance(U.lock_name("uml", OUT, a, A.fixed_cfg_from or ""))
    Xd = features_v(a)
    print(
        f"==== старт {datetime.datetime.now().isoformat(timespec='seconds')}: протокол v3.0, {'напрям' if DIR else 'волатильність'}, {a}; "
        f"горизонти {A.hs}; буфер {U.GAP_U}; {'лише валідаційні відрізки' if A.folds_only else 'валідація + тест'}; режим «{REGIME}»",
        flush=True,
    )
    for h in map(int, A.hs.split(",")):
        assert h in U.HS_U
        P = U.parts_u(a, h, with_blocks=bool(A.blocks), folds_only=A.folds_only)
        U.guard_parts(P, a, allow_test=not A.folds_only)
        for kind in (A.labels.split(",") if DIR else [None]):
            for fs in A.fs.split(","):
                cols = columns(a, fs)
                Xr = Xd[cols].values.astype(np.float64)
                valid = ~np.isnan(Xr).any(1)
                for model in A.models.split(","):
                    if not DIR and h <= 21 and model in V2_MODELS and not A.recompute_v2:
                        continue  # результати v2.0 (та сама схема і код; check_u.py)
                    try:
                        run_one(a, h, kind, P, fs, Xr, valid, model)
                    except SystemExit:
                        raise
                    except Exception:
                        n_err += 1
                        log_error(ERR, f"{a} {A.task} h{h} {kind} {fs} {model}")
                        print(
                            f"ПОМИЛКА: {a} {A.task} h{h} {kind} {fs} {model} — подробиці в {ERR}; розрахунок продовжується",
                            flush=True,
                        )
    print(
        f"==== {datetime.datetime.now().isoformat(timespec='seconds')}: {a} — готово"
        + (f"; помилок {n_err}" if n_err else ""),
        flush=True,
    )
sys.exit(1 if n_err else 0)
