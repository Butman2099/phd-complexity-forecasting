"""Протокол v3.0: перевірки коду єдиної схеми (scripts/uni), виконані до фіксації протоколу і перед розрахунком на ПК.

  1. Частини: uni.parts_u(a, h) для h ≤ 21 тотожні wfv.parts_v(a) протоколу v2.0 (усі відрізки, тест, блоки); для h =
     42,
     63 — ті самі навчальні частини, вилучення рядків 5-го відрізка t ≥ s_тест − h, мітки і цілі навчальних рядків не
     заходять у частину оцінювання.
  2. Мітки: дати збігаються з вибіркою; останні h рядків — NaN, решта визначені; частки нейтральних міток ≈ 25 %
     (допуск 23,5–27 %).
  3. Відтворення протоколу v2.0 новим кодом (волатильність, h = 14, лише валідація): k-NN BTC-USD T + E + C проти
     results/vol_ml (точний збіг між середовищами); HAR, HAR + VIX, NAIVE, MEAN проти results/vol_base (до 10⁻⁹
     відносно); GRU-FCN, 2 епохи, на процесорі: run_u_dl.py проти run_vol_dl.py у тому самому середовищі (тотожно).
  4. Витік (напрям і волатильність; LR / гребенева модель, градієнтний бустинг, HAR і мережа; лише валідація): заміна
     цілей рядків ≥ s₅ − 301 шумом (R3_U_CORRUPT) не змінює жодного прогнозу; заміна цілей рядків ≥ s₅ − 320 змінює
     прогнози 5-го відрізка (позитивний контроль).
Вихід: check/check_u.md. Код виходу ≠ 0, якщо хоч одна перевірка не пройдена.
Запуск: python scripts/check/check_u.py [--skip_dl] [--skip_v2] [--skip_leak]
"""

import os, sys, json, subprocess, tempfile, shutil, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SCR = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SCR, "uni"))
import uni as U
from wfv import parts_v
from wf import bounds

ROOT = U.ROOT
PY = sys.executable
SKIP_DL = "--skip_dl" in sys.argv
SKIP_V2 = "--skip_v2" in sys.argv
SKIP_LEAK = "--skip_leak" in sys.argv or os.path.exists(U.LOCK)
rep, bad = [], []


def ok(name, cond, detail=""):
    """Запис результату перевірки."""
    rep.append(f"- {'OK' if cond else 'ПОМИЛКА'} — {name}" + (f": {detail}" if detail else ""))
    if not cond:
        bad.append(name)
    print(rep[-1], flush=True)


# 1. частини
for a in ("SPX", "BTC", "BRENT"):
    Pv = parts_v(a)
    for h in (5, 14, 21):
        Pu = U.parts_u(a, h)
        same = len(Pu) == len(Pv) and all(
            n1 == n2 and np.array_equal(t1, t2) and np.array_equal(e1, e2) for (n1, t1, e1), (n2, t2, e2) in zip(Pu, Pv)
        )
        ok(f"частини {a} h = {h} тотожні v2.0", same)
    n, ts, folds = bounds(a)
    for h in (42, 63):
        Pu = U.parts_u(a, h)
        F = {k: (t, e) for k, t, e in Pu}
        Fv = {k: (t, e) for k, t, e in Pv}
        same_tr = all(np.array_equal(F[k][0], Fv[k][0]) for k in F)
        f5 = F["fold5"][1]
        cond = (
            same_tr
            and f5[-1] + h < ts
            and len(f5) == folds[4][1] - folds[4][0] - h
            and all(F[k][0][-1] + h < F[k][1][0] for k in F)
        )
        ok(f"частини {a} h = {h}", cond, f"навчальні частини як у v2.0: {same_tr}; 5-й відрізок {len(f5)} рядків")

# 2. мітки
cal = pd.read_csv(os.path.join(U.LAB_DIR, "calibration_u.csv"))
ok(
    "калібрування міток: частки нейтральних ≈ 25 % (23,5–27 %)",
    bool(
        ((cal[["share_TB", "share_FH", "share_TS"]] >= 0.235) & (cal[["share_TB", "share_FH", "share_TS"]] <= 0.27))
        .all()
        .all()
    ),
    f"діапазон {cal[['share_TB', 'share_FH', 'share_TS']].values.min():.3f}–{cal[['share_TB', 'share_FH', 'share_TS']].values.max():.3f}",
)
for a in ("SPX", "BTC", "BRENT"):
    n = U.n_rows(a)
    good = True
    for h in U.HS_U:
        for k in U.LABEL_KINDS:
            y = U.label_u(a, k, h)
            good &= bool(
                np.isnan(y[n - h :]).all()
                and np.isfinite(y[: n - h]).all()
                and set(np.unique(y[: n - h])) <= {-1.0, 0.0, 1.0}
            )
    ok(f"мітки {a}: останні h рядків NaN, решта ∈ {{−1, 0, 1}}", good)


def run(args, env_extra=None):
    """Запуск скрипта в підпроцесі (помилка — зупинка перевірки)."""
    env = dict(os.environ)
    env.update(env_extra or {})
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run(
        [PY] + args, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-3000:])
        raise SystemExit(f"не вдалося: {' '.join(args)}")
    return r


TMP = tempfile.mkdtemp(prefix="check_u_", dir=os.path.join(ROOT, "results"))
try:
    # 3. відтворення v2.0
    if not SKIP_V2:
        run(
            [
                "scripts/uni/run_u_ml.py",
                "--task",
                "vol",
                "--assets",
                "BTC",
                "--hs",
                "14",
                "--fs",
                "TEC",
                "--models",
                "kNN",
                "--folds_only",
                "--recompute_v2",
                "--out",
                os.path.join(TMP, "ml"),
            ]
        )
        x = pd.read_parquet(os.path.join(TMP, "ml", "vol", "BTC", "h14", "TEC", "kNN", "val_all.parquet"))
        y = pd.read_parquet(os.path.join(ROOT, "results", "vol_ml", "BTC", "h14", "TEC", "kNN", "val_all.parquet"))
        jx = json.load(open(os.path.join(TMP, "ml", "vol", "BTC", "h14", "TEC", "kNN", "done.json"), encoding="utf-8"))
        jy = json.load(
            open(os.path.join(ROOT, "results", "vol_ml", "BTC", "h14", "TEC", "kNN", "done.json"), encoding="utf-8")
        )
        d = (
            float(np.max(np.abs(x.yhat.values - y.yhat.values)))
            if len(x) == len(y) and (x.row.values == y.row.values).all()
            else np.inf
        )
        ok(
            "класичні (k-NN, BTC-USD, h = 14) — новий код = розрахунок v2.0",
            d < 1e-9 and jx["best_cfg_id"] == jy["best_cfg_id"],
            f"max |Δŷ| = {d:.1e}",
        )
        run(
            [
                "scripts/uni/run_u_base.py",
                "--assets",
                "BTC",
                "--hs",
                "14",
                "--bases",
                "HAR,HARVIX,NAIVE,MEAN",
                "--folds_only",
                "--out",
                os.path.join(TMP, "base"),
            ]
        )
        dm = 0.0
        for b in ("HAR", "HARVIX", "NAIVE", "MEAN"):
            x = pd.read_parquet(os.path.join(TMP, "base", "BTC", "h14", b, "val.parquet"))
            y = pd.read_parquet(os.path.join(ROOT, "results", "vol_base", "BTC", "h14", b, "val.parquet"))
            dm = max(dm, float(np.max(np.abs(x.sig2.values - y.sig2.values) / y.sig2.values)))
        ok("бази (BTC-USD, h = 14) — новий код = розрахунок v2.0", dm < 1e-9, f"max відносна |Δσ̂²| = {dm:.1e}")
        if not SKIP_DL:
            common = [
                "--assets",
                "BTC",
                "--hs",
                "14",
                "--archs",
                "GRUFCN",
                "--fs",
                "TE",
                "--folds_only",
                "--folds",
                "5",
                "--cfgs",
                "1",
                "--max_epochs",
                "2",
                "--device",
                "cpu",
                "--threads",
                "1",
            ]
            run(["scripts/vol/run_vol_dl.py"] + common + ["--out", os.path.join(TMP, "v2dl")])
            run(["scripts/uni/run_u_dl.py", "--task", "vol"] + common + ["--out", os.path.join(TMP, "udl")])
            x = pd.read_parquet(os.path.join(TMP, "v2dl", "BTC", "h14", "TE", "GRUFCN", "cfg1_fold5_s0.parquet"))
            y = pd.read_parquet(os.path.join(TMP, "udl", "vol", "BTC", "h14", "TE", "GRUFCN", "cfg1_fold5_s0.parquet"))
            d = float(np.max(np.abs(x.yhat.values - y.yhat.values)))
            ok(
                "мережа GRU-FCN (волатильність, процесор) — новий код = код v2.0",
                d == 0.0 and x.s2.iloc[0] == y.s2.iloc[0],
                f"max |Δŷ| = {d:.1e}",
            )
    # 4. витік (лише до фіксації: після фіксації заміна цілей заборонена)
    s5 = bounds("BTC")[2][4][0]
    if SKIP_LEAK:
        rep.append(
            "- перевірку на витік пропущено (після фіксації або --skip_leak; виконано до фіксації — check/check_u.md у хмарі)"
        )

    def ml_preds(task, model, tag, cor):
        out = os.path.join(TMP, f"leak_{task}_{model}_{tag}")
        extra = ["--labels", "TB"] if task == "dir" else []
        run(
            [
                "scripts/uni/run_u_ml.py",
                "--task",
                task,
                "--assets",
                "BTC",
                "--hs",
                "63",
                "--fs",
                "TEC",
                "--models",
                model,
                "--n_cfg_max",
                "1",
                "--folds_only",
                "--out",
                out,
            ]
            + extra,
            {"R3_U_CORRUPT": cor} if cor else None,
        )
        key = "TB_h63" if task == "dir" else "h63"
        v = pd.read_parquet(os.path.join(out, task, "BTC", key, "TEC", model + "_n1", "val_all.parquet"))
        return v, ("p" if task == "dir" else "yhat")

    for task, model in ((("dir", "LR"), ("vol", "Ridge"), ("dir", "HGB"), ("vol", "HGB")) if not SKIP_LEAK else ()):
        v0, col = ml_preds(task, model, "clean", None)
        v1, _ = ml_preds(task, model, "neg", f"BTC:{s5 - 301}")
        v2, _ = ml_preds(task, model, "pos", f"BTC:{s5 - 320}")
        same = np.array_equal(v0[col].values, v1[col].values)
        f5 = v0.part.values == "fold5"
        changed = not np.allclose(v0[col].values[f5], v2[col].values[f5])
        tn = "напрям" if task == "dir" else "волатильність"
        ok(
            f"витік, {model} ({tn}, h = 63): заміна цілей рядків ≥ s₅ − 301 (поза навчальною частиною 5-го відрізка) не змінює прогнозів",
            same,
        )
        ok(f"витік, {model} ({tn}): позитивний контроль (заміна в навчальній частині змінює прогнози)", changed)
    if not SKIP_LEAK:

        def har_preds(tag, cor):
            out = os.path.join(TMP, f"leakhar_{tag}")
            run(
                [
                    "scripts/uni/run_u_base.py",
                    "--assets",
                    "BTC",
                    "--hs",
                    "63",
                    "--bases",
                    "HAR",
                    "--folds_only",
                    "--out",
                    out,
                ],
                {"R3_U_CORRUPT": cor} if cor else None,
            )
            v = pd.read_parquet(os.path.join(out, "BTC", "h63", "HAR", "val.parquet"))
            return v.yhat.values, v.part.values

        (q0, pt), (q1, _), (q2, _) = (
            har_preds("clean", None),
            har_preds("neg", f"BTC:{s5 - 301}"),
            har_preds("pos", f"BTC:{s5 - 320}"),
        )
        ok("витік, HAR (h = 63): заміна цілей рядків ≥ s₅ − 301 не змінює прогнозів", np.array_equal(q0, q1))
        ok("витік, HAR: позитивний контроль", not np.allclose(q0[pt == "fold5"], q2[pt == "fold5"]))
    if not SKIP_DL and not SKIP_LEAK:

        def dl_preds(tag, cor):
            out = os.path.join(TMP, f"leakdl_{tag}")
            run(
                [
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
                    "cpu",
                    "--threads",
                    "1",
                    "--out",
                    out,
                ],
                {"R3_U_CORRUPT": cor} if cor else None,
            )
            return pd.read_parquet(
                os.path.join(out, "dir", "BTC", "TB_h63", "TEC", "LSTMFCN", "cfg0_fold5_s0.parquet")
            ).p.values

        p0, p1, p2 = dl_preds("clean", None), dl_preds("neg", f"BTC:{s5 - 301}"), dl_preds("pos", f"BTC:{s5 - 320}")
        ok("витік, мережа (напрям, h = 63): заміна міток рядків ≥ s₅ − 301 не змінює прогнозів", np.array_equal(p0, p1))
        ok("витік, мережа: позитивний контроль", not np.allclose(p0, p2))
finally:
    shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(os.path.join(ROOT, "check"), exist_ok=True)
open(os.path.join(ROOT, "check", "check_u.md"), "w", encoding="utf-8").write(
    "# Перевірка коду єдиної схеми (протокол v3.0)\n\n"
    + f"Режим: {U.regime_u()}\n\n"
    + "\n".join(rep)
    + "\n\n"
    + ("Усі перевірки пройдено.\n" if not bad else f"Не пройдено: {len(bad)}.\n")
)
print("\nУсі перевірки пройдено." if not bad else f"\nНЕ ПРОЙДЕНО: {bad}")
sys.exit(1 if bad else 0)
