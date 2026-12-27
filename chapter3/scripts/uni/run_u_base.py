"""Протокол v3.0: економетричні й наївні бази прогнозу волатильності для h = 42, 63 (підрозділ 3.1, формули
(3.21)–(3.22); для h = 5 / 14 / 21 — результати протоколу v2.0, vol/run_base_vol.py).

Ті самі бази, що в run_base_vol.py: HAR, HAR + VIX (МНК, денна складова з нижньою межею — 1-й процентиль додатних r²
навчальної частини; s² — позавибіркові залишки внутрішньої перевірки з проміжком max(21, h)), GARCH(1, 1)-t (σ̂²_t —
середнє прогнозів умовної дисперсії на 1…h днів), NAIVE (RV_t^(−h)), MEAN. Частини — uni.parts_u(a, h). Для h ≤ 21
тотожно протоколу v2.0 (перевіряє check/check_u.py).
Тест — лише після фіксації протоколу v3.0; до того — --folds_only.
Вихід: <out>/<актив>/h<h>/<база>/{val.parquet, test_static.parquet, test_wf.parquet, done.json}.
Запуск: python scripts/uni/run_u_base.py [--assets ...] [--hs 42,63] [--bases HAR,HARVIX,GARCH,NAIVE,MEAN]
[--folds_only]
"""

import argparse, os, sys, time, datetime, numpy as np, pandas as pd, warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uni as U
from r3 import load, write_parquet, write_json, read_json_safe, log_error, single_instance, ROOT
import targets as T
from volm import qlike, mse_log
import run_base_vol as RB

warnings.filterwarnings("ignore")
BASES = RB.BASES


def fit_har_u(a, h, tr, ev_list, vix, gap):
    """Як run_base_vol.fit_har, проміжок внутрішньої перевірки — gap (max(21, h))."""
    y = U.target_u(a, "vol", h)[0]
    ok = np.isfinite(y[tr]) & (tr >= T.HAR_LAGS[-1] - 1)
    tr = tr[ok]
    if vix is not None:
        tr = tr[np.isfinite(vix[tr])]
    assert np.all(np.diff(tr) == 1)
    itr, iva = T.inner_split(len(tr), gap, U.INNER_SHARE)
    Zi = T.har_matrix(a, T.r2_floor(a, tr[itr]), vix)
    (pv,), _ = RB.har_fit_predict(Zi, y, tr[itr], [tr[iva]])
    s2 = float(np.var(y[tr[iva]] - pv, ddof=1))
    fl = T.r2_floor(a, tr)
    Z = T.har_matrix(a, fl, vix)
    for e in ev_list:
        assert np.isfinite(Z[e]).all()
    preds, beta = RB.har_fit_predict(Z, y, tr, ev_list)
    return preds, s2, dict(beta=beta.tolist(), floor=fl, n_train=int(len(tr)))


def predict(base, a, h, tr, ev_list, vix):
    """Прогнози бази для частин оцінювання (HAR, HAR + VIX, GARCH, NAIVE або MEAN)."""
    y, rv = U.target_u(a, "vol", h)
    if base in ("HAR", "HARVIX"):
        preds, s2, info = fit_har_u(a, h, tr, ev_list, vix if base == "HARVIX" else None, U.inner_gap_ml(h))
        return [(p, T.to_var(p, s2)) for p in preds], s2, info
    if base == "GARCH":
        vs, info = RB.fit_garch(a, h, tr, ev_list)
        return [(np.log(v), v) for v in vs], 0.0, info
    if base == "NAIVE":
        rb = T.rv_bwd(a, h)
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
    ap.add_argument("--hs", default="42,63")
    ap.add_argument("--bases", default=",".join(BASES))
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--folds_only", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "u3", "base"))
    A = ap.parse_args()
    if not A.folds_only:
        U.require_lock_u("run_u_base.py")
    REG = U.regime_u()
    single_instance(U.lock_name("ubase", A.out))
    ERR = os.path.join(A.out, "errors.txt")
    n_err = 0
    from prepv import features_v

    for a in A.assets.split(","):
        vix = features_v(a)["vix"].values.astype(float)
        X0 = load(a)[0]
        dts = pd.to_datetime(X0["date"]).values
        for h in map(int, A.hs.split(",")):
            assert h in U.HS_U
            P = U.parts_u(a, h, with_blocks=bool(A.blocks), folds_only=A.folds_only)
            U.guard_parts(P, a, allow_test=not A.folds_only)
            F = {n: (tr, ev) for n, tr, ev in P}
            folds = [n for n in F if n.startswith("fold")]
            bl = [n for n in F if n.startswith("b")]
            key = f"h{h}"
            y, rv = U.target_u(a, "vol", h)
            for base in A.bases.split(","):
                od = os.path.join(A.out, a, key, base)
                done = os.path.join(od, "done.json")
                j = read_json_safe(done)
                if j is not None:
                    assert (
                        bool(j.get("folds_only")) == A.folds_only and j.get("regime") == REG
                    ), f"{od}: наявний результат іншого режиму"
                    continue
                try:
                    t0 = time.time()
                    rows = []
                    info = dict(
                        asset=a,
                        key=key,
                        h=h,
                        base=base,
                        gap=U.GAP_U,
                        inner_gap=U.inner_gap_ml(h),
                        folds_only=A.folds_only,
                        regime=REG,
                        folds={},
                    )
                    for n in folds:
                        tr, ev = F[n]
                        res = predict(base, a, h, tr, [ev], vix)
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
                        res = predict(base, a, h, tr_s, [ev_s], vix)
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
                                res = predict(base, a, h, tr, [ev], vix)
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
