"""Протокол v2.0: економетричні і наївні бази прогнозу волатильності, h = 5, 14, 21 (підрозділ 3.1, формули
(3.21)–(3.22)).

Частини ті самі, що в run_vol_ml.py (5 валідаційних відрізків; тест — статичний варіант і щорічне перенавчання на
розширюваному вікні), буфер 301.
  HAR    — y_t^(h) = β₀ + β_d ln max(r_t², f) + β_w ln RV_t^(−5) + β_m ln RV_t^(−21) + ε, МНК (Corsi, 2009; 21 замість
           22 рядків), f — 1-й процентиль додатних r² навчальної частини; σ̂² = exp(ŷ + s²/2), s² — як у класичних
                           моделей
           (позавибіркові залишки внутрішньої перевірки: 15 %, проміжок 21);
  HARVIX — HAR + ln VIX_t (ознака vix набору E: для S&P 500 і Brent — значення попереднього дня, для BTC-USD — того
           самого);
  GARCH  — GARCH(1, 1) з t-розподілом і нульовим середнім (пакет arch; доходності у %), параметри — за навчальною
           частиною, умовна дисперсія оновлюється рекурсивно за фактичними доходностями до t; σ̂²_t = (1/h) Σ_{k=1..h}
           E_t σ²_{t+k};
  NAIVE  — остання реалізована дисперсія: σ̂²_t = RV_t^(−h);
  MEAN   — середнє навчальної частини: σ̂² = середнє RV^(h), ŷ = середнє ln RV^(h).
Для GARCH, NAIVE і MEAN ŷ = ln σ̂² (MEAN — середнє ln RV) і s² = 0. --target pk (лише BTC-USD, описово) — HAR за оцінкою
Паркінсона. Тест — лише після фіксації протоколу v2.0 (wfv.require_lock); до того — --folds_only.
Вихід: <out>/<актив>/<h…>/<база>/{val.parquet, test_static.parquet, test_wf.parquet, done.json}.
Запуск: python scripts/vol/run_base_vol.py [--assets ...] [--hs 5,14,21] [--bases HAR,HARVIX,GARCH,NAIVE,MEAN]
        [--folds_only]
"""

import argparse, os, sys, time, datetime, json, numpy as np, pandas as pd, warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exp"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exp_d"))
sys.path.insert(0, HERE)
from r3 import load, write_parquet, write_json, read_json_safe, log_error, single_instance, ROOT
import targets as T
from wfv import parts_v, require_lock, guard_parts, GAP_V, INNER_SHARE, INNER_GAP_ML, regime, lock_name
from volm import qlike, mse_log

BASES = ["HAR", "HARVIX", "GARCH", "NAIVE", "MEAN"]
warnings.filterwarnings("ignore")


def har_fit_predict(Z, y, tr, ev_list):
    """МНК на рядках tr (Z — регресори, без пропусків); прогнози для ev_list."""
    Xm = np.column_stack([np.ones(len(tr)), Z[tr]])
    beta, *_ = np.linalg.lstsq(Xm, y[tr], rcond=None)
    return [np.column_stack([np.ones(len(e)), Z[e]]) @ beta for e in ev_list], beta


def fit_har(a, h, kind, tr, ev_list, vix=None):
    """HAR (± ln VIX) з позавибірковим s²: нижня межа r² і МНК — за внутрішньою навчальною частиною для s², за всією —
    для прогнозу."""
    y = T.target(a, h, kind)[0]
    ok = np.isfinite(y[tr]) & (tr >= T.HAR_LAGS[-1] - 1)
    tr = tr[ok]
    if vix is not None:
        tr = tr[np.isfinite(vix[tr])]
    assert np.all(np.diff(tr) == 1)
    itr, iva = T.inner_split(len(tr), INNER_GAP_ML, INNER_SHARE)
    fl_i = (
        T.r2_floor(a, tr[itr])
        if kind == "cc"
        else float(np.percentile(T.parkinson_daily(a)[tr[itr]][T.parkinson_daily(a)[tr[itr]] > 0], T.FLOOR_Q))
    )
    Zi = T.har_matrix(a, fl_i, vix, kind)
    (pv,), _ = har_fit_predict(Zi, y, tr[itr], [tr[iva]])
    s2 = float(np.var(y[tr[iva]] - pv, ddof=1))
    fl = (
        T.r2_floor(a, tr)
        if kind == "cc"
        else float(np.percentile(T.parkinson_daily(a)[tr][T.parkinson_daily(a)[tr] > 0], T.FLOOR_Q))
    )
    Z = T.har_matrix(a, fl, vix, kind)
    for e in ev_list:
        assert np.isfinite(Z[e]).all()
    preds, beta = har_fit_predict(Z, y, tr, ev_list)
    return preds, s2, dict(beta=beta.tolist(), floor=fl, n_train=int(len(tr)))


def fit_garch(a, h, tr, ev_list):
    """GARCH(1, 1)-t, нульове середнє: параметри — за рядками tr; прогноз для рядків ev (дані — до останнього рядка ev
    включно)."""
    from arch import arch_model

    r = T.returns(a) * 100.0
    e_end = max(int(e[-1]) for e in ev_list)
    t0 = int(tr[0])
    last = int(tr[-1]) + 1
    am = arch_model(r[t0 : e_end + 1], mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False)
    res = am.fit(last_obs=last - t0, disp="off", options={"maxiter": 1000})
    out = []
    for e in ev_list:
        fc = res.forecast(horizon=h, start=int(e[0]) - t0, reindex=False, method="analytic")
        v = fc.variance.values[: len(e)].mean(1) / 1e4
        assert len(v) == len(e)
        out.append(v)
    p = res.params
    return out, dict(
        omega=float(p["omega"]),
        alpha=float(p["alpha[1]"]),
        beta=float(p["beta[1]"]),
        nu=float(p["nu"]),
        persistence=float(p["alpha[1]"] + p["beta[1]"]),
        convergence=int(res.convergence_flag),
        n_train=int(last - t0),
    )


def predict(base, a, h, kind, tr, ev_list, vix):
    """[(ŷ, σ̂²)] для кожного масиву рядків ev_list, s² і відомості про модель."""
    y, rv = T.target(a, h, kind)
    if base in ("HAR", "HARVIX"):
        preds, s2, info = fit_har(a, h, kind, tr, ev_list, vix if base == "HARVIX" else None)
        return [(p, T.to_var(p, s2)) for p in preds], s2, info
    if base == "GARCH":
        vs, info = fit_garch(a, h, tr, ev_list)
        return [(np.log(v), v) for v in vs], 0.0, info
    if base == "NAIVE":
        rb = T.rv_bwd(a, h) if kind == "cc" else T._bwd_mean(T.parkinson_daily(a), h)
        return [(np.log(rb[e]), rb[e]) for e in ev_list], 0.0, {}
    if base == "MEAN":
        t = tr[np.isfinite(y[tr])]
        m, ml = float(np.mean(rv[t])), float(np.mean(y[t]))
        return [(np.full(len(e), ml), np.full(len(e), m)) for e in ev_list], 0.0, dict(mean_rv=m, mean_y=ml)
    raise ValueError(base)


def main():
    """Розрахунок баз для активів і горизонтів з контрольними точками."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="SPX,BTC,BRENT")
    ap.add_argument("--hs", default="5,14,21")
    ap.add_argument("--bases", default=",".join(BASES))
    ap.add_argument("--target", default="cc", choices=["cc", "pk"])
    ap.add_argument("--gap", type=int, default=GAP_V)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--folds_only", action="store_true")
    ap.add_argument("--out", default=None)
    A = ap.parse_args()
    A.out = A.out or os.path.join(ROOT, "results", "vol_base" if A.target == "cc" else "vol_base_pk")
    if not A.folds_only:
        require_lock("run_base_vol.py")
    if A.target == "pk":
        assert A.assets == "BTC" and A.bases in (
            "HAR",
            "HAR,NAIVE",
            "NAIVE,HAR",
        ), "Паркінсон — лише BTC-USD, HAR / NAIVE"
    single_instance(lock_name("volbase", A.out))
    ERR = os.path.join(A.out, "errors.txt")
    n_err = 0
    from prepv import features_v

    for a in A.assets.split(","):
        vix = features_v(a)["vix"].values.astype(float)
        P = parts_v(a, A.gap, with_blocks=bool(A.blocks), folds_only=A.folds_only)
        guard_parts(P, a, allow_test=not A.folds_only)
        F = {n: (tr, ev) for n, tr, ev in P}
        folds = [n for n in F if n.startswith("fold")]
        bl = [n for n in F if n.startswith("b")]
        X0 = load(a)[0]
        dts = pd.to_datetime(X0["date"]).values
        for h in map(int, A.hs.split(",")):
            key = f"pk_h{h}" if A.target == "pk" else f"h{h}"
            y, rv = T.target(a, h, A.target)
            for base in A.bases.split(","):
                od = os.path.join(A.out, a, key, base)
                done = os.path.join(od, "done.json")
                j = read_json_safe(done)
                if j is not None:
                    assert (
                        bool(j.get("folds_only")) == A.folds_only and j.get("regime", "до фіксації") == regime()
                    ), f"{od}: наявний результат іншого режиму"
                    continue
                try:
                    t0 = time.time()
                    rows = []
                    info = dict(
                        asset=a, key=key, base=base, gap=A.gap, folds_only=A.folds_only, regime=regime(), folds={}
                    )
                    for n in folds:
                        tr, ev = F[n]
                        res = predict(base, a, h, A.target, tr, [ev], vix)
                        (yp, sp), s2, inf = res[0][0], res[1], res[2]
                        rows.append(
                            pd.DataFrame(
                                {
                                    "row": ev,
                                    "date": dts[ev],
                                    "part": n,
                                    "y": y[ev],
                                    "rv": rv[ev],
                                    "yhat": yp,
                                    "s2": s2,
                                    "sig2": sp,
                                }
                            )
                        )
                        info["folds"][n] = dict(
                            qlike=qlike(rv[ev], sp), mse_log=mse_log(y[ev], yp), s2=s2, **{k: v for k, v in inf.items()}
                        )
                    write_parquet(pd.concat(rows, ignore_index=True), os.path.join(od, "val.parquet"))
                    info["val_qlike_mean"] = float(np.mean([v["qlike"] for v in info["folds"].values()]))
                    if not A.folds_only:
                        tr_s, ev_s = F["test"]
                        res = predict(base, a, h, A.target, tr_s, [ev_s], vix)
                        (yp, sp), s2, inf = res[0][0], res[1], res[2]
                        write_parquet(
                            pd.DataFrame(
                                {
                                    "row": ev_s,
                                    "date": dts[ev_s],
                                    "y": y[ev_s],
                                    "rv": rv[ev_s],
                                    "yhat": yp,
                                    "s2": s2,
                                    "sig2": sp,
                                }
                            ),
                            os.path.join(od, "test_static.parquet"),
                        )
                        info["static"] = dict(s2=s2, **inf)
                        out = []
                        for k, n in enumerate(bl):
                            tr, ev = F[n]
                            if k == 0:
                                yb, sb, s2b, infb = yp[: len(ev)], sp[: len(ev)], s2, inf
                            else:
                                res = predict(base, a, h, A.target, tr, [ev], vix)
                                (yb, sb), s2b, infb = res[0][0], res[1], res[2]
                            out.append(
                                pd.DataFrame(
                                    {
                                        "row": ev,
                                        "date": dts[ev],
                                        "y": y[ev],
                                        "rv": rv[ev],
                                        "yhat": yb,
                                        "s2": s2b,
                                        "sig2": sb,
                                        "block": k + 1,
                                    }
                                )
                            )
                            info.setdefault("blocks", []).append(dict(block=n, s2=s2b, **infb))
                        D = pd.concat(out, ignore_index=True)
                        assert np.array_equal(D.row.values, ev_s)
                        write_parquet(D, os.path.join(od, "test_wf.parquet"))
                    info["seconds"] = round(time.time() - t0, 1)
                    write_json(info, done)
                    print(
                        f"{a}/{key}/{base}: QLIKE валідації {info['val_qlike_mean']:.4f}, {info['seconds']} с",
                        flush=True,
                    )
                except SystemExit:
                    raise
                except Exception:
                    n_err += 1
                    log_error(ERR, f"{a} {key} {base}")
                    print(f"ПОМИЛКА: {a} {key} {base} — див. {ERR}", flush=True)
    print(
        f"==== {datetime.datetime.now().isoformat(timespec='seconds')}: бази — готово"
        + (f"; помилок {n_err}" if n_err else ""),
        flush=True,
    )
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()
