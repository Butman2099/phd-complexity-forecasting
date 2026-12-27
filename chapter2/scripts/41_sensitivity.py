"""Перевірки чутливості S1–S8 (протокол, розд. 12; додаток Г, табл. Г.8): група «усі події», окремо за ринками.

S1, S2 — передкризове вікно H = 40 і 20 днів; S3 — точка відліку в день піку замість початку ядра; S4 — каталоги за
сусідніми параметрами правила (ε0 = 3,0, T_min = 3, z_k = 2,75 і ε0 = 2,5, T_min = 5, z_k = 2,5); S5 — лише «чисті»
вікна без кваліфікованих ядер у [τ − W − H; τ − 1]; S6 — статистика тренду Кендалла замість Δ_H; S7 — лінійні масштаби
MF-DFA 10…W − 1; S8 — BTC-USD лише з даними Yahoo Finance (з 17.09.2014). S9 (неоднозначні тригери як екзогенні) рахує
70_levelA_extra.py. Для перевірок чутливості — 1 999 циклічних зсувів (у протоколі кількість не задано; 1 999 достатньо
для номінальних p і поправки БХ у сім'ї з 78 тестів).
Вихід: validation/sens_<S>.csv, validation/sens_summary.csv.
Запуск: python scripts/41_sensitivity.py <S1|S2|S3|S4|S5|S6|S7|S8|summary>
"""

import importlib.util, sys, os, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import kendalltau

R = Path(__file__).resolve().parents[1]


def load(name, file):
    """Імпорт скрипта з теки scripts як модуля (назви файлів починаються з цифр)."""
    spec = importlib.util.spec_from_file_location(name, R / 'scripts' / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ind = load('ind', '30_indicators.py')
vl = load('vl', '20_validation_lib.py')
ev2 = load('ev2', '02_events.py')
V = R / 'validation'
NAMES = ind.ALL_NAMES
R_S = int(os.environ.get('R_SENS', 1999))
A_, M_ = vl.load_catalog()


def series(a):
    """Ряди всіх стовпців файла індикаторів активу на рядках ряду цін."""
    df = pd.read_parquet(R / 'indicators' / f'{a}_indicators.parquet')
    n = vl.n_rows(a)
    out = {}
    for c in list(df.columns[2:]):
        x = np.full(n, np.nan)
        x[df.t.values] = df[c].values
        out[c] = x
    return out, n


def run_levels(a, I, n, ev, calm, H, stat='delta', names=NAMES, tag=''):
    """AUC і тест циклічного зсуву для набору індикаторів за заданих подій, спокійних точок і статистики."""
    w = vl.W[a]
    offs = vl.shift_offsets(n, R_S, min_shift=w + H, seed=vl.SEED)
    f = (lambda x: vl.delta_series(x, H)) if stat == 'delta' else (lambda x: kendall_full(x, H))
    rows = []
    for c in names:
        src = c if c in I else c
        d = f(I[src])
        au = vl.auc(d[ev], d[calm])
        p = vl.two_sided_p(au, vl.shift_null(d, {'g': ev}, calm, offs)['g'])
        base = c.replace('MFlin_', '')
        rows.append(
            dict(asset=a, indicator=base, n_e=int(np.sum(~np.isnan(d[ev]))), n_c=len(calm), auc=au, p_shift=p, tag=tag)
        )
    out = pd.DataFrame(rows)
    out['p_bh'] = vl.bh(out.p_shift.values)
    return out


def kendall_full(x, H):
    """Статистика тренду Кендалла у передкризовому вікні [τ − H; τ − 1] для кожної точки τ (перевірка S6)."""
    out = np.full(len(x), np.nan)
    t = np.arange(H)
    for tau in range(H, len(x)):
        seg = x[tau - H : tau]
        ok = ~np.isnan(seg)
        if ok.mean() >= 0.8:
            out[tau] = kendalltau(t[ok], seg[ok])[0]
    return out


def alt_catalog(eps0, tmin, zk, zc=5.0, Tc=45):
    """Каталог подій за іншими параметрами правила (перевірка S4)."""
    allq, main = [], []
    for a in vl.ASSETS:
        dd = ev2.drawdowns(a, eps0, tmin)
        q = ev2.classify(dd, zk, zc, Tc, vl.W[a])
        q['asset'] = a
        allq.append(q)
        main.append(q[q.main])
    return pd.concat(allq), pd.concat(main)


def sens(S):
    """Перевірка чутливості S1–S8 для трьох ринків (validation/sens_<S>.csv)."""
    res = []
    for a in vl.ASSETS:
        I, n = series(a)
        w = vl.W[a]
        E = M_[(M_.asset == a) & M_.eligible]
        H = {'S1': 40, 'S2': 20}.get(S, 60)
        calm = np.flatnonzero(vl.calm_mask(a, H, A_, M_, n))
        ev = E.i0.values.astype(int)
        names = NAMES
        if S == 'S3':
            ev = E.i_peak.values.astype(int)
            ev = ev[ev >= w + H]
        elif S == 'S4':
            for tag, prm in [('S4a', (3.0, 3, 2.75)), ('S4b', (2.5, 5, 2.5))]:
                Aq, Mq = alt_catalog(*prm)
                Mq = Mq[Mq.asset == a]
                evx = Mq.i0.values.astype(int)
                evx = evx[evx >= w + H]
                cm = np.flatnonzero(vl.calm_mask(a, H, Aq, Mq, n))
                res.append(run_levels(a, I, n, evx, cm, H, tag=tag))
            continue
        elif S == 'S5':
            Q = A_[A_.asset == a]

            def clean(t):
                return not ((Q.i1 >= t - w - H) & (Q.i0 <= t - 1)).any()

            ev = np.array([t for t in ev if clean(t)])
            calm = np.array([t for t in calm if clean(t)])
            if len(ev) < 8:
                continue
        elif S == 'S7':
            names = ['MFlin_' + c for c in ind.MF_NAMES]
        elif S == 'S8':
            if a != 'BTC':
                continue
            s = pd.read_csv(R / 'data' / 'series_BTC.csv', parse_dates=['date'])
            sp = int(np.flatnonzero(s.date >= '2014-09-17')[0])
            ev = ev[ev - H - w + 1 >= sp]
            calm = calm[calm - H - w + 1 >= sp]
        res.append(run_levels(a, I, n, ev, calm, H, stat='kendall' if S == 'S6' else 'delta', names=names, tag=S))
    out = pd.concat(res)
    out.to_csv(V / f'sens_{S}.csv', index=False)
    print(out.groupby(['tag', 'asset'])[['p_bh']].apply(lambda g: (g < 0.05).sum()))


def summary():
    """Зведення перевірок: значущі після БХ в основному розрахунку і в перевірці, їх збіг (Жаккар) і частка
    збережених (p < 0,05 з тим самим напрямом)."""
    main = pd.read_csv(V / 'results_main.csv')
    main = main[main.group == 'all']
    rows = []
    for f in sorted(V.glob('sens_S*.csv')):
        S = pd.read_csv(f)
        if 'asset' not in S.columns:
            continue
        for (tag, a), g in S.groupby(['tag', 'asset']):
            m = main[main.asset == a].set_index('indicator')
            g2 = g.set_index('indicator')
            common = g2.index.intersection(m.index)
            A_set = set(m.loc[common][m.loc[common]['level_A']].index)
            B_set = set(g2.loc[common][g2.loc[common]['p_bh'] < 0.05].index)
            jac = len(A_set & B_set) / len(A_set | B_set) if (A_set | B_set) else np.nan
            keep = [
                c
                for c in A_set
                if (g2.loc[c, 'p_shift'] < 0.05) and (np.sign(g2.loc[c, 'auc'] - 0.5) == np.sign(m.loc[c, 'auc'] - 0.5))
            ]
            rows.append(
                dict(
                    check=tag,
                    asset=a,
                    n_main=len(A_set),
                    n_sens=len(B_set),
                    jaccard=jac,
                    share_kept=len(keep) / len(A_set) if A_set else np.nan,
                    n_e=int(g.n_e.median()),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(V / 'sens_summary.csv', index=False)
    print(out.round(2).to_string())


if __name__ == '__main__':
    S = sys.argv[1]
    if S == 'summary':
        summary()
    else:
        sens(S)
