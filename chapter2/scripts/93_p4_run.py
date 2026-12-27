"""Перевірка в межах режиму вибухового зростання за зафіксованим протоколом (підрозділ 2.3; протокол
validation/Протокол_П4_сигнал_бульбашки.md, фіксація — validation/p4/p4_lock.json).

Чи несуть 20 показників, стійких для подій з бульбашкою, інформацію понад сам факт режиму: у межах режиму вибухового
зростання зміна індикаторів в останні 20 днів перед початком кризової події порівнюється з їхньою зміною в решту днів
того самого режиму (зведений показник і окремі індикатори, тест циклічного зсуву, заздалегідь визначені перевірки).
Запуск: python scripts/93_p4_run.py loader   — перевірка завантаження індикаторів: відтворення AUC розвідувального
                                              аналізу (validation/bubble_groups.csv); новий контраст не обчислюється
        python scripts/93_p4_run.py counts   — кількість точок відліку і подій за варіантами (лише ціни, ознака режиму,
                                              каталог)
        python scripts/93_p4_run.py dry      — прогін усього коду на синтетичних індикаторах замість справжніх
                                              (перевірка працездатності до фіксації); вихід — validation/p4/dry/
        python scripts/93_p4_run.py main     — основний аналіз і всі заздалегідь визначені перевірки; виконується лише
                                              за збігу SHA-256 протоколу, коду і даних із p4_lock.json (з поправками)
Вихід: validation/p4/p4_results.csv (окремі індикатори), p4_composite.csv (зведені показники), p4_events.csv (події),
p4_counts.csv, p4_summary.json (висновок).
"""

import importlib.util, sys, json, time, hashlib, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location('p4', R / 'scripts' / '91_p4_lib.py')
p4 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p4)
V = R / 'validation' / 'p4'
CFG = json.loads((R / 'scripts' / '91_p4_config.json').read_text())
HF = CFG['hf_main']
HF_ALT = CFG['hf_alt']
ONLY_B = CFG['only_B_main']
R_MAIN = CFG['R_main']
R_SENS = CFG['R_sens']
MIN_NEG = CFG['min_neg_market']
MIN_EVENTS = CFG['min_events']
ALPHA = CFG['alpha']
A_, M_ = p4.load_catalog()
CONF = list(p4.CONF)
SIGNS = [p4.CONF[c] for c in CONF]
PARS = ['ентропії', 'MF-DFA', 'RQA', 'граф видимості']


def verify_lock():
    """Звірка контрольних сум протоколу, коду і даних з p4_lock.json (з урахуванням поправок)."""
    lock = json.loads((V / 'p4_lock.json').read_text())
    cur = dict(lock['sha256'])
    bad = []
    for am in lock.get('amendments', []):
        cur.update(am['sha256'])
    for rel, h in cur.items():
        if hashlib.sha256((R / rel).read_bytes()).hexdigest() != h:
            bad.append(rel)
    if bad:
        raise SystemExit('Фіксацію порушено, розрахунок не виконується: ' + ', '.join(bad))
    return lock


def setup(hf, H, only_B, markets=None):
    """Класи точок відліку (позитивні, негативні) і події для варіанта (h_f, H, лише події з ознакою B, ринки)."""
    F = {a: p4.load_regime(a) for a in p4.ASSETS}
    P, N, EV = {}, {}, {}
    for a in markets or p4.ASSETS:
        P[a], N[a], EV[a] = p4.classes(a, F[a], A_, M_, hf, H, only_B)
    use = [a for a in P if len(N[a]) >= MIN_NEG]
    return {a: P[a] for a in use}, {a: N[a] for a in use}, {a: EV[a] for a in use}


def sizes(P, N, EV):
    """(кількість подій, позитивних і негативних точок відліку) варіанта."""
    mk = list(P)
    return (
        int(sum(len(np.unique(EV[a])) for a in mk)),
        int(sum(len(P[a]) for a in mk)),
        int(sum(len(N[a]) for a in mk)),
    )


def counts():
    """Кількість точок відліку і подій за варіантами (validation/p4/p4_counts.csv)."""
    rows = []
    F = {a: p4.load_regime(a) for a in p4.ASSETS}
    for hf in sorted({HF, HF_ALT}):
        for only_B in (False, True):
            for a in p4.ASSETS:
                P, N, ev = p4.classes(a, F[a], A_, M_, hf, p4.H_MAIN, only_B)
                u = np.unique(ev)
                rows.append(
                    dict(
                        hf=hf,
                        only_B=only_B,
                        asset=a,
                        regime_days=int(F[a].sum()),
                        regime_episodes=p4.episodes(np.flatnonzero(F[a])),
                        n_pos=len(P),
                        n_events=len(u),
                        n_events_B=int(M_.loc[u, 'B'].astype(bool).sum()),
                        n_neg=len(N),
                        neg_episodes=p4.episodes(N),
                        in_pooled=len(N) >= MIN_NEG,
                    )
                )
    o = pd.DataFrame(rows)
    o.to_csv(V / 'p4_counts.csv', index=False)
    print(o.to_string())


def loader():
    """Відтворення AUC розвідувального аналізу (події з ознакою B проти спокійних якорів, Δ̃, без вилучення)."""
    ref = pd.read_csv(R / 'validation' / 'bubble_groups.csv')
    ref = ref[(ref.group == 'bubble') & (ref.level == 'raw')].set_index('indicator').auc
    H = p4.H_MAIN
    I, calm, ev = {}, {}, {}
    for a in p4.ASSETS:
        I[a], n = p4.load_indicators(a, p4.NAMES)
        calm[a] = np.flatnonzero(p4.vl.calm_mask(a, H, A_, M_, n))
        E = M_[(M_.asset == a) & M_.eligible]
        ev[a] = E[E.origin.isin(['endogenous', 'mixed'])].i0.values.astype(int)
    mx = 0.0
    for c in p4.NAMES:
        pos, neg = [], []
        for a in p4.ASSETS:
            d = p4.delta_series(I[a][c], H)
            z = p4.vl.robust_z(d, d[calm[a]])
            pos.append(z[ev[a]])
            neg.append(z[calm[a]])
        mx = max(mx, abs(p4._auc(np.concatenate(pos), np.concatenate(neg)) - ref[c]))
    print(
        'подій:',
        sum(len(v) for v in ev.values()),
        '; найбільша різниця AUC з bubble_groups.csv за 78 індикаторами:',
        mx,
    )
    (V / 'p4_loader_check.json').write_text(
        json.dumps(dict(n_events=int(sum(len(v) for v in ev.values())), max_abs_auc_diff=float(mx)))
    )


def analyse(tag, I, hf, H, only_B, markets=None, controls=None, R_rep=R_SENS, seed=0):
    """Окремі індикатори: AUC, двобічне p (усі 78), однобічне p у заявленому напрямі (20 показників сім'ї)."""
    P, N, EV = setup(hf, H, only_B, markets)
    mk = list(P)
    n_ev, n_pos, n_neg = sizes(P, N, EV)
    offs = p4.offsets(mk, R_rep, seed=p4.SEED + seed)
    C = {a: np.column_stack([p4.delta_series(I[a][k], H) for k in controls]) for a in mk} if controls else None
    rows = []
    for c in p4.NAMES:
        D = {a: p4.delta_series(I[a][c], H) for a in mk}
        miss_p = float(np.mean(np.concatenate([np.isnan(D[a][P[a]]) for a in mk]))) if n_pos else np.nan
        miss_n = float(np.mean(np.concatenate([np.isnan(D[a][N[a]]) for a in mk]))) if n_neg else np.nan
        row = dict(
            variant=tag,
            indicator=c,
            paradigm=p4.PARADIGM[c],
            confirmatory=c in p4.CONF,
            sign=p4.CONF.get(c, 0),
            markets='+'.join(mk),
            n_events=n_ev,
            n_pos=n_pos,
            n_neg=n_neg,
            miss_pos=miss_p,
            miss_neg=miss_n,
            auc=np.nan,
            p_two=np.nan,
            p_one=np.nan,
            null_q05=np.nan,
            null_q50=np.nan,
            null_q95=np.nan,
        )
        if n_ev >= MIN_EVENTS and miss_p <= 0.2 and miss_n <= 0.2:
            obs, null = p4.shift_test(D, P, N, offs, C)
            q = np.nanquantile(null, [0.05, 0.5, 0.95])
            row.update(
                auc=obs,
                p_two=p4.p_two_sided(obs, null),
                p_one=p4.p_one_sided(obs, null, p4.CONF[c]) if c in p4.CONF else np.nan,
                null_q05=q[0],
                null_q50=q[1],
                null_q95=q[2],
            )
        rows.append(row)
    df = pd.DataFrame(rows)
    cf = df.confirmatory.values
    df['p_two_bh78'] = p4.bh(df.p_two.values)
    df['p_one_bh20'] = np.nan
    df['p_one_holm20'] = np.nan
    df.loc[cf, 'p_one_bh20'] = p4.bh(df.loc[cf, 'p_one'].values)
    df.loc[cf, 'p_one_holm20'] = p4.holm(df.loc[cf, 'p_one'].values)
    return df, (P, N, EV, mk)


def composite_tests(tag, I, hf, H, only_B, markets=None, controls=None, R_rep=R_SENS, seed=0, paradigms=False):
    """Зведений показник сім'ї (і, за paradigms=True, чотирьох парадигм): AUC, однобічне p (AUC > 0,5)."""
    P, N, EV = setup(hf, H, only_B, markets)
    mk = list(P)
    n_ev, n_pos, n_neg = sizes(P, N, EV)
    offs = p4.offsets(mk, R_rep, seed=p4.SEED + seed)
    C = {a: np.column_stack([p4.delta_series(I[a][k], H) for k in controls]) for a in mk} if controls else None
    sets = [('усі 20', CONF)] + ([(u, [c for c in CONF if p4.PARADIGM[c] == u]) for u in PARS] if paradigms else [])
    rows = []
    for name, members in sets:
        row = dict(
            variant=tag,
            composite=name,
            n_indicators=len(members),
            markets='+'.join(mk),
            n_events=n_ev,
            n_pos=n_pos,
            n_neg=n_neg,
            auc=np.nan,
            p_one=np.nan,
            null_q05=np.nan,
            null_q50=np.nan,
            null_q95=np.nan,
        )
        if n_ev >= MIN_EVENTS:
            D = {
                a: p4.composite([p4.delta_series(I[a][c], H) for c in members], [p4.CONF[c] for c in members])
                for a in mk
            }
            obs, null = p4.shift_test(D, P, N, offs, C)
            q = np.nanquantile(null, [0.05, 0.5, 0.95])
            row.update(auc=obs, p_one=p4.p_one_sided(obs, null, 1), null_q05=q[0], null_q50=q[1], null_q95=q[2])
        rows.append(row)
    return rows


def verdict(comp, df):
    """Правило висновку протоколу (розд. 8): вердикт визначає зведений показник сім'ї в основному варіанті."""
    c0 = comp[(comp.variant == 'main') & (comp.composite == 'усі 20')].iloc[0]
    if np.isnan(c0.auc):
        return dict(verdict='перевірку не виконано: подій менше за мінімум', n_events=int(c0.n_events))
    ok = bool(c0.p_one < ALPHA)
    par = comp[(comp.variant == 'main') & (comp.composite != 'усі 20')].copy()
    par['p_holm'] = p4.holm(par.p_one.values)
    c = df[(df.variant == 'main') & df.confirmatory]
    return dict(
        verdict='підтверджено' if ok else 'не підтверджено',
        n_events=int(c0.n_events),
        n_pos=int(c0.n_pos),
        n_neg=int(c0.n_neg),
        markets=c0.markets,
        composite_auc=float(c0.auc),
        composite_p_one=float(c0.p_one),
        composite_null_q95=float(c0.null_q95),
        paradigms={
            r.composite: dict(auc=float(r.auc), p_one=float(r.p_one), p_holm=float(r.p_holm)) for r in par.itertuples()
        },
        paradigms_significant_holm=par[par.p_holm < ALPHA].composite.tolist() if ok else [],
        indicators_bh=c[c.p_one_bh20 < ALPHA].indicator.tolist(),
        indicators_holm=c[c.p_one_holm20 < ALPHA].indicator.tolist(),
        indicators_nominal=c[c.p_one < ALPHA].indicator.tolist(),
        n_in_declared_direction=int((np.sign(c.auc - 0.5) == c.sign).sum()),
        auc_declared_median=float(np.median(0.5 + c.sign * (c.auc - 0.5))),
    )


def synthetic_indicators():
    """Синтетичні ряди замість індикаторів (для режиму dry): ковзні середні білого шуму з вікном W; справжні значення не
    читаються."""
    rng = np.random.default_rng(5)
    I = {}
    for a in p4.ASSETS:
        n = p4.n_rows(a)
        w = p4.W[a]
        I[a] = {}
        for c in p4.NAMES + p4.CTRL:
            x = np.array(pd.Series(rng.standard_normal(n + w)).rolling(w).mean().values[w:])
            x[: w - 1] = np.nan
            I[a][c] = x
    return I


def main(dry=False):
    """Основний аналіз і заздалегідь визначені перевірки (dry=True — на синтетичних індикаторах)."""
    global V, R_MAIN, R_SENS
    t0 = time.time()
    if dry:
        lock = dict(fixed_at='dry')
        V = V / 'dry'
        V.mkdir(exist_ok=True)
        R_MAIN, R_SENS = 499, 199
        I = synthetic_indicators()
    else:
        lock = verify_lock()
        I = {a: p4.load_indicators(a)[0] for a in p4.ASSETS}
    # --- основний варіант
    df, (P, N, EV, mk) = analyse('main', I, HF, p4.H_MAIN, ONLY_B, R_rep=R_MAIN, seed=1)
    out = [df]
    comp = composite_tests('main', I, HF, p4.H_MAIN, ONLY_B, R_rep=R_MAIN, seed=2, paradigms=True)
    print('main', round(time.time() - t0), 's', flush=True)
    # --- описово за подіями: медіана Δ̃ за позитивними якорями події (стандартизація — за негативними якорями ринку)
    ev_rows = []
    for a in mk:
        Zc = p4.composite([p4.delta_series(I[a][c], p4.H_MAIN) for c in CONF], SIGNS)
        for c, d, s in [(c, p4.delta_series(I[a][c], p4.H_MAIN), p4.CONF[c]) for c in CONF] + [('усі 20', Zc, 1)]:
            r = p4._std_market(d[P[a]], d[N[a]], min_neg=MIN_NEG)
            if r is None:
                continue
            for e in np.unique(EV[a]):
                ev_rows.append(
                    dict(
                        asset=a,
                        event_id=M_.loc[e, 'event_id'],
                        t0=str(M_.loc[e, 't0'])[:10],
                        B=bool(M_.loc[e, 'B']),
                        indicator=c,
                        sign=s,
                        n_anchors=int((EV[a] == e).sum()),
                        med_dtilde=float(np.nanmedian(r[0][EV[a] == e])),
                    )
                )
    pd.DataFrame(ev_rows).to_csv(V / 'p4_events.csv', index=False)
    # --- заздалегідь визначені перевірки чутливості (протокол, розд. 9)
    S = [
        ('S1_hf_alt', dict(hf=HF_ALT, H=60, only_B=ONLY_B)),
        ('S2_H40', dict(hf=HF, H=40, only_B=ONLY_B)),
        ('S3_H20', dict(hf=HF, H=20, only_B=ONLY_B)),
        ('S4_controls', dict(hf=HF, H=60, only_B=ONLY_B, controls=p4.CTRL)),
        ('S5_BTC', dict(hf=HF, H=60, only_B=ONLY_B, markets=['BTC'])),
        ('S6_events_alt', dict(hf=HF, H=60, only_B=not ONLY_B)),
    ]
    for j, (tag, kw) in enumerate(S):
        out.append(analyse(tag, I, R_rep=R_SENS, seed=10 + j, **kw)[0])
        comp += composite_tests(tag, I, R_rep=R_SENS, seed=30 + j, **kw)
        print(tag, round(time.time() - t0), 's', flush=True)
    res = pd.concat(out, ignore_index=True)
    res.to_csv(V / 'p4_results.csv', index=False)
    comp = pd.DataFrame(comp)
    comp.to_csv(V / 'p4_composite.csv', index=False)
    sens = {}
    for tag, _ in S:
        c0 = comp[(comp.variant == tag)].iloc[0]
        c = res[(res.variant == tag) & res.confirmatory]
        sens[tag] = dict(
            markets=c0.markets,
            n_events=int(c0.n_events),
            n_pos=int(c0.n_pos),
            n_neg=int(c0.n_neg),
            composite_auc=float(c0.auc),
            composite_p_one=float(c0.p_one),
            n_nominal=int((c.p_one < ALPHA).sum()),
            n_bh=int((c.p_one_bh20 < ALPHA).sum()),
            n_in_declared_direction=int((np.sign(c.auc - 0.5) == c.sign).sum()),
        )
    m = res[res.variant == 'main']
    summ = dict(
        locked_at=lock['fixed_at'],
        computed_at=pd.Timestamp.now('UTC').isoformat(timespec='seconds'),
        config=CFG,
        main=verdict(comp, res),
        sensitivity=sens,
        descriptive_78=dict(
            n_tested=int(m.p_two.notna().sum()),
            nominal=int((m.p_two < ALPHA).sum()),
            bh=m[m.p_two_bh78 < ALPHA].indicator.tolist(),
        ),
    )
    json.dump(summ, open(V / 'p4_summary.json', 'w'), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=float))


if __name__ == '__main__':
    {'loader': loader, 'counts': counts, 'main': main, 'dry': lambda: main(dry=True)}[sys.argv[1]]()
