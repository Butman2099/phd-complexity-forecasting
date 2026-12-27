"""Перевірка в межах режиму вибухового зростання: збирання протоколу з шаблону (таблиці кількостей і перевірок на
синтетичних даних) і фіксація контрольних сум SHA-256.

Запуск: python scripts/94_p4_protocol_build.py draft  — чернетка протоколу (без фіксації)
        python scripts/94_p4_protocol_build.py lock   — остаточний файл протоколу і validation/p4/p4_lock.json
"""

import hashlib, json, sys, datetime, platform, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
V = R / 'validation' / 'p4'
CFG = json.loads((R / 'scripts' / '91_p4_config.json').read_text())
NAME = {'SPX': 'S&P 500', 'BTC': 'BTC-USD', 'BRENT': 'Brent'}
f = lambda v, d=2: f'{v:.{d}f}'.replace('.', ',')
pc = lambda v: '—' if pd.isna(v) else f'{100 * v:.0f}'
th = lambda n: f'{int(n):,}'.replace(',', ' ')


def regime_table():
    """Таблиця протоколу: частка днів режиму за ринками."""
    rows = []
    for a in NAME:
        r = pd.read_csv(V / f'regime_{a}.csv')
        x = r.regime.values
        d = np.diff(np.concatenate([[0], x, [0]]))
        L = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
        rows.append(
            f"| {NAME[a]} | {th(len(r))} | {th(x.sum())} | {f(100 * x.mean(), 1)} | {len(L)} | {int((L >= 20).sum())} | {int(L.max())} | {th(((r.p < 0.05) & (r.drift <= 0)).sum())} |"
        )
    return (
        '| Ринок | Днів з тестом | Днів режиму, F = 1 | Частка, % | Відрізків режиму | з них від 20 днів | Найдовший, днів | Днів з p < 0,05 і від\'ємним приростом (не режим) |\n'
        '|---|---|---|---|---|---|---|---|\n' + '\n'.join(rows)
    )


def counts_table():
    """Таблиця протоколу: кількість точок відліку і подій за варіантами."""
    c = pd.read_csv(V / 'p4_counts.csv')
    rows = []
    for hf in sorted(c.hf.unique()):
        for ob in (False, True):
            s = c[(c.hf == hf) & (c.only_B == ob)]
            p = s[s.in_pooled]
            for r in s.itertuples():
                rows.append(
                    f"| {hf} | {'лише з ознакою B' if ob else 'усі придатні'} | {NAME[r.asset]} | {r.n_events} ({r.n_events_B}) | {r.n_pos} | {r.n_neg} | {r.neg_episodes} | {'так' if r.in_pooled else 'ні'} |"
                )
            rows.append(
                f"| {hf} | {'лише з ознакою B' if ob else 'усі придатні'} | **об'єднана вибірка** | **{p.n_events.sum()} ({p.n_events_B.sum()})** | **{p.n_pos.sum()}** | **{p.n_neg.sum()}** | **{p.neg_episodes.sum()}** | |"
            )
    return (
        '| h~f~ | Події | Ринок | Подій з позитивними якорями (з них з ознакою B) | Позитивних якорів | Негативних якорів | Відрізків негативних якорів | Входить до об\'єднаної вибірки |\n'
        '|---|---|---|---|---|---|---|---|\n' + '\n'.join(rows)
    )


def sim_tables():
    """Таблиці протоколу: розмір і потужність тестів на синтетичних індикаторах."""
    s = pd.read_csv(V / 'p4_sim.csv')
    rows = []
    for r in s.itertuples():
        rows.append(
            f"| {r.hf} | {'з ознакою B' if r.only_B else 'усі'} | {'+'.join(NAME[m] for m in r.markets.split('+'))} | {r.n_events} | {r.model} | {f(r.delta, 1)} | {f(r.auc_mean)} | {pc(r.reject_one)} | {pc(r.reject_two)} | {pc(r.reject_one_res)} |"
        )
    t1 = (
        '**Таблиця П4.1.** Окремий синтетичний індикатор: частка відхилень H~0~ на рівні 5 %, % (δ = 0 — частка хибних відхилень, δ > 0 — потужність; 400 повторень, 499 зсувів)\n\n'
        '| h~f~ | Події | Ринки | Подій | Модель | δ | Середній AUC | Однобічний тест | Двобічний тест | Однобічний, залишок після вилучення контрольного ряду |\n'
        '|---|---|---|---|---|---|---|---|---|---|\n' + '\n'.join(rows)
    )
    fam = pd.concat([pd.read_csv(p) for p in sorted(V.glob('p4_sim_family_*.csv'))], ignore_index=True)
    rows = []
    for r in fam.sort_values(['markets', 'model', 'delta'], ascending=[False, True, True]).itertuples():
        rows.append(
            f"| {'+'.join(NAME[m] for m in r.markets.split('+'))} | {r.n_events} | {r.model} | {f(r.delta)} | {f(r.auc_comp_mean)} | {pc(r.reject_comp)} | {pc(r.reject_par1)} | {pc(r.reject_par3)} | {pc(r.reject_k1)} | {pc(r.reject_k5)} | {f(r.mean_n_sig, 1)} |"
        )
    t2 = (
        '**Таблиця П4.2.** Сім\'я з 20 корельованих синтетичних індикаторів, h~f~ = 20, усі придатні події: частка відхилень на рівні 5 %, % (200 повторень, 299 зсувів)\n\n'
        '| Ринки | Подій | Модель | δ | Середній AUC зведеного показника | Зведений показник (первинний тест) | Хоча б одна парадигма (Холм, 4) | Щонайменше три парадигми (Холм, 4) | Хоча б один показник з 20 (БХ) | Щонайменше 5 з 20 у трьох парадигмах (БХ) | Середня кількість значущих з 20 (БХ) |\n'
        '|---|---|---|---|---|---|---|---|---|---|---|\n' + '\n'.join(rows)
    )
    z = pd.read_csv(V / 'p4_sim_size.csv')
    t3 = (
        '**Таблиця П4.3.** Первинний тест (зведений показник) за правильної нульової гіпотези: частка хибних відхилень, % (h~f~ = 20, усі придатні події, S&P 500 + BTC-USD; 1 000 повторень, 499 зсувів)\n\n'
        '| Модель | Середній AUC | Стандартне відхилення AUC | Рівень 1 % | Рівень 5 % | Рівень 10 % |\n|---|---|---|---|---|---|\n'
        + '\n'.join(
            f"| {r.model} | {f(r.auc_mean)} | {f(r.auc_sd)} | {f(100 * r.reject_01, 1)} | {f(100 * r.reject_05, 1)} | {f(100 * r.reject_10, 1)} |"
            for r in z.itertuples()
        )
    )
    return t1 + '\n\n' + t2 + '\n\n' + t3


def build(lock):
    """Збирання протоколу з шаблону; lock=True — ще й фіксація контрольних сум (p4_lock.json)."""
    import numba, scipy, pyarrow

    md = (V / 'protokol_p4_template.md').read_text()
    now = datetime.datetime.now(datetime.timezone.utc)
    rep = {
        '<<LOCKDATE>>': now.strftime('%d.%m.%Y о %H:%M UTC') if lock else '(ЧЕРНЕТКА — ще не зафіксовано)',
        '<<HF>>': str(CFG['hf_main']),
        '<<HFALT>>': str(CFG['hf_alt']),
        '<<MINEV>>': str(CFG['min_events']),
        '<<LOADERDIFF>>': f"{json.loads((V / 'p4_loader_check.json').read_text())['max_abs_auc_diff']:.1e}".replace(
            '.', ','
        ),
        '<<REGIMETABLE>>': regime_table(),
        '<<COUNTSTABLE>>': counts_table(),
        '<<SIMTABLES>>': sim_tables(),
        '<<ENV>>': f"Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}, pyarrow {pyarrow.__version__}, numba {numba.__version__}",
    }
    for k, v in rep.items():
        assert k in md, k
        md = md.replace(k, v)
    assert '<<' not in md, md[md.index('<<') : md.index('<<') + 40]
    out = R / 'validation' / 'Протокол_П4_сигнал_бульбашки.md'
    out.write_text(md)
    if not lock:
        print('чернетку записано:', out)
        return
    h = lambda p: hashlib.sha256((R / p).read_bytes()).hexdigest()
    files = (
        [
            'validation/Протокол_П4_сигнал_бульбашки.md',
            'validation/p4/protokol_p4_template.md',
            'scripts/90_p4_regime.py',
            'scripts/91_p4_lib.py',
            'scripts/91_p4_config.json',
            'scripts/92_p4_sim.py',
            'scripts/92b_p4_sim_family.py',
            'scripts/92c_p4_sim_size.py',
            'scripts/93_p4_run.py',
            'scripts/94_p4_protocol_build.py',
            'scripts/95_p4_verify.py',
            'scripts/bsadf.py',
            'scripts/20_validation_lib.py',
            'events/catalog_main_final.csv',
            'events/catalog_all.csv',
            'validation/ch22_corr_pooled.csv',
            'validation/bubble_groups.csv',
            'validation/bubble_groups_trend.csv',
            'validation/p4/p4_counts.csv',
            'validation/p4/p4_sim.csv',
            'validation/p4/p4_sim_size.csv',
            'validation/p4/p4_loader_check.json',
        ]
        + [f'validation/p4/{p.name}' for p in sorted(V.glob('p4_sim_family_*.csv'))]
        + [f'validation/p4/regime_{a}.csv' for a in NAME]
        + [f'data/series_{a}.csv' for a in NAME]
        + [f'indicators/{a}_indicators.parquet' for a in NAME]
    )
    lk = {
        'fixed_at': now.isoformat(timespec='seconds'),
        'note': 'Протокол П4 зафіксовано до розрахунку нового контрасту на справжніх індикаторах: до фіксації обчислено лише ознаку режиму (ціни), '
        'кількість якорів, перевірку на синтетичних даних і відтворення вже опублікованих AUC розвідувального аналізу.',
        'config': CFG,
        'sha256': {p: h(p) for p in files},
        'contrast_computed': False,
    }
    json.dump(lk, open(V / 'p4_lock.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(lk, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    build(lock=sys.argv[1] == 'lock')
