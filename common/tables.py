"""Таблиці дисертації: побудова з файлів результатів і звірка з надрукованими значеннями.

Для кожної таблиці з розрахунковими значеннями є функція, яка читає лише готові файли результатів (CSV, JSON), що їх
записали скрипти розділів, і складає рядки таблиці в тому вигляді, у якому їх надруковано. Надруковані клітинки зберігає
common/printed_tables.json (витяг із тексту дисертації), тож таблицю можна звірити з дисертацією клітинка за клітинкою.
Звірка не враховує номерів джерел [n], виду апострофа, нерозривних пробілів і напівжирного накреслення.

Таблиці без розрахунків (огляди, визначення, переліки параметрів) сюди не входять: 1.1, 1.3, 1.5–1.9, 2.3–2.6, 2.10,
2.13, 2.14, 3.1, 3.4 (крім кількості параметрів), 3.6–3.9.

Запуск: python common/tables.py                    # звірка всіх таблиць, для яких є файли результатів
        python common/tables.py 2.8 3.10 Е.1       # вибрані таблиці; ключ --print друкує рядки
"""

import json, os, re, sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R1 = ROOT / 'chapter1'
R2 = Path(os.environ.get('R2_ROOT', ROOT / 'chapter2'))
R3 = Path(os.environ.get('R3_ROOT', ROOT / 'chapter3'))
EV, VAL = R2 / 'events', R2 / 'validation'
AN3 = R3 / 'analysis' / 'u3'

ASSETS = ['SPX', 'BTC', 'BRENT']
NAME = {'SPX': 'S&P 500', 'BTC': 'BTC-USD', 'BRENT': 'Brent'}
LABELS = ['FH', 'TB', 'TS']
HS = [5, 14, 21, 42, 63]

ENT = 'ApEn SampEn FuzzEn K2En CondEn PermEn DispEn SyDyEn BubbEn SlopEn IncrEn DistEn GridEn RangEn DivEn CoSiEn PhasEn AttnEn EnofEn SpecEn'.split()
MF = 'dAlpha dF AlphaMax AlphaMin AlphaMean Alpha0 dAlphaR dAlphaL Asym dS D1 D2 hFI AlphaCF Carea dDL dDR'.split()
RQA = 'RR DET DIV L LEn LAM TT VEn WEn Wavg VDiv WVDiv DETRR LAMDET DiagRR'.split()
NVG = (
    'AlgConn Energy SpecRad SpecGap SpecMom3 NatConn GIC DegMax EigC CloseC InfoC BetwMax HarmC Assort AvgDegConn AvgClust '
    'Transit SqClust Density Diameter Radius LocEff GlobEff ApLen SmallW TSP'
).split()
ALL78 = ENT + MF + RQA + NVG

# друковані назви показників; індекси — у позначеннях _{…}, як у printed_tables.json
LABEL = {
    'dAlpha': 'Δα', 'dF': 'Δf', 'AlphaMax': 'α_{max}', 'AlphaMin': 'α_{min}', 'AlphaMean': 'α_{mean}', 'Alpha0': 'α_{0}',
    'dAlphaR': 'Δα_{R}', 'dAlphaL': 'Δα_{L}', 'Asym': 'A', 'dS': 'ΔS', 'D1': 'D_{1}', 'D2': 'D_{2}', 'AlphaCF': 'α_{CF}',
    'Carea': 'C_{area}', 'dDL': 'ΔD_{L}', 'dDR': 'ΔD_{R}', 'Wavg': 'W_{avg}', 'DETRR': 'DET/RR', 'LAMDET': 'LAM/DET',
}  # fmt: skip
NVG_UA = {
    'AlgConn': 'алгебраїчна зв’язність', 'Energy': 'енергія', 'SpecRad': 'спектральний радіус', 'SpecGap': 'спектральна щілина',
    'SpecMom3': 'третій спектральний момент', 'NatConn': 'природна зв’язність', 'GIC': 'індекс складності графа',
    'DegMax': 'максимальний ступінь', 'EigC': 'центральність власного вектора', 'CloseC': 'центральність близькості',
    'InfoC': 'інформаційна центральність', 'BetwMax': 'макс. центральність посередництва', 'HarmC': 'гармонічна центральність',
    'Assort': 'асортативність', 'AvgDegConn': 'ступенева зв’язність сусідів', 'AvgClust': 'середня кластеризація',
    'Transit': 'транзитивність', 'SqClust': 'квадратна кластеризація', 'Density': 'щільність', 'Diameter': 'діаметр',
    'Radius': 'радіус', 'LocEff': 'локальна ефективність', 'GlobEff': 'глобальна ефективність', 'ApLen': 'середня довжина шляху',
    'SmallW': 'малосвітовість', 'TSP': 'вартість задачі комівояжера',
}  # fmt: skip
MODEL = {
    'kNN': 'k-NN', 'HGB': 'бустинг', 'LSTMFCN': 'LSTM-FCN', 'GRUFCN': 'GRU-FCN', 'HARVIX': 'HAR + VIX', 'GARCH': 'GARCH(1, 1)-t',
}  # fmt: skip
FEATS = {None: '—', '': '—', 'TE': 'T + E', 'TEC': 'T + E + C'}
ML_DIR = ['LR', 'Ridge', 'SGD', 'kNN', 'RF', 'GP', 'HGB']
ML_VOL = ['Lasso', 'Ridge', 'SGD', 'kNN', 'RF', 'GP', 'HGB']
HYB = ['LSTMFCN', 'GRUFCN', 'MACNN', 'TapNet']
REF = ['FCN', 'ResNet', 'InceptionTime', 'RNN', 'GRU']
BASES = ['HAR', 'HARVIX', 'GARCH', 'NAIVE', 'MEAN']


# ---------------------------------------------------------------- оформлення чисел
def num(x, nd=2, sign=False):
    """Число з десятковою комою і знаком мінус «−»; відсутнє значення — «—»; sign — друкувати «+»."""
    if x is None or pd.isna(x) or not np.isfinite(x):
        return '—'
    s = f'{abs(x):.{nd}f}'
    if sign and float(s) == 0:
        return s.replace('.', ',')
    return ('−' if x < 0 else '+' if sign else '') + s.replace('.', ',')


def neg0(x, nd=2):
    """Як num, але від'ємне число, що округлюється до нуля, друкується без мінуса."""
    s = num(x, nd)
    return s.lstrip('−') if s.startswith('−') and float(s[1:].replace(',', '.')) == 0 else s


def pval(p):
    """p-значення: «< 0,001» або три знаки."""
    return '< 0,001' if p < 0.001 else num(p, 3)


def interval(d, lo, hi, sign=False):
    """Оцінка з 95 % довірчим інтервалом."""
    return f'{num(d, 3, True)} [{num0(lo, sign)}; {num0(hi, sign)}]'


def num0(x, sign=False):
    """Межа інтервалу: три знаки, нуль без знака."""
    return num(x, 3, True) if sign else neg0(x, 3)


def thousands(v):
    """Ціле з пробілом між розрядами."""
    return f'{int(v):,}'.replace(',', ' ')


def date(s):
    """Дата дд.мм.рррр."""
    return pd.Timestamp(s).strftime('%d.%m.%Y')


def ind_label(c, ua=False):
    """Друкована назва показника; ua — для мір графа додати українську назву в дужках."""
    return LABEL.get(c, c) + (f' ({NVG_UA[c]})' if ua and c in NVG_UA else '')


def model_label(m):
    """Друкована назва моделі."""
    return MODEL.get(m, m)


@lru_cache(maxsize=None)
def csv(path):
    """Читання CSV (з кешем)."""
    return pd.read_csv(path)


def blank_repeats(rows, col=0):
    """Назва групи друкується лише в першому рядку групи."""
    last = None
    for r in rows:
        if r[col] == last:
            r[col] = ''
        else:
            last = r[col]
    return rows


TABLES = {}


def table(number):
    """Реєстрація функції, що будує таблицю з указаним номером."""

    def deco(fn):
        TABLES[number] = fn
        return fn

    return deco


# ================================================================ розділ 1
@table('1.2')
def t1_2():
    """Описова статистика і тести денних доходностей (chapter1/scripts/10_stylized_facts.py)."""
    s = json.load(open(R1 / 'results' / 'stylized_facts.json', encoding='utf-8'))
    star = lambda v, p, nd=2: (thousands(round(v)) if nd is None else num(v, nd)) + (
        '***' if p < 0.01 else '**' if p < 0.05 else ''
    )
    adf = lambda v, p: star(v, p) if p < 0.05 else f"{num(v, 2)} (p = {num(p, 3 if 0.05 <= p < 0.1 else 2)})"
    items = [
        ('Період', lambda q: f"{date(q['start'])}–{date(q['end'])}"),
        ('Кількість доходностей', lambda q: thousands(q['N'])),
        ('Середнє, %', lambda q: num(q['mean_pct'], 3)),
        ('Стандартне відхилення, % (річне)', lambda q: f"{num(q['sd_pct'], 3)} ({num(q['ann_vol_pct'], 1)})"),
        ('Асиметрія', lambda q: num(q['skew'], 2)),
        ('Ексцес', lambda q: num(q['exkurt'], 2)),
        ('Мінімум / максимум, %', lambda q: f"{num(q['min_pct'], 2)} / {num(q['max_pct'], 2)}"),
        ('Частка днів із |z| > 3, % (гауссівський розподіл: 0,27)', lambda q: num(q['share_3sd_pct'], 2)),
        ('Тест Жарка–Бера', lambda q: star(q['JB'], q['JB_p'], None)),
        ('ADF для ln P (константа і тренд)', lambda q: adf(q['ADF_lnP'], q['ADF_lnP_p'])),
        ('ADF для r (константа)', lambda q: adf(q['ADF_r'], q['ADF_r_p'])),
        ('Q(10) Льюнга–Бокса для r', lambda q: star(q['LB_r'], q['LB_r_p'], 1)),
        ('Q(10) Льюнга–Бокса для |r|', lambda q: star(q['LB_abs'], q['LB_abs_p'], None)),
        ('ARCH-LM(10)', lambda q: star(q['ARCH'], q['ARCH_p'], None)),
        ('Показник хвоста Хілла: лівий / правий', lambda q: f"{num(q['hill_left'], 2)} / {num(q['hill_right'], 2)}"),
        ('Показник Херста (DFA): r / |r|', lambda q: f"{num(q['H_r'], 2)} / {num(q['H_abs'], 2)}"),
    ]
    return [[lab] + [fn(s[a]) for a in ASSETS] for lab, fn in items]


@table('1.4')
def t1_4():
    """Лише розрахункові рядки табл. 1.4: річна волатильність і найбільше просідання."""
    s = json.load(open(R1 / 'results' / 'stylized_facts.json', encoding='utf-8'))
    vol = lambda q: f"{num(q['ann_vol_pct'], 1)} ({num(q['roll_vol_min'], 1)}–{num(q['roll_vol_max'], 1)})"
    dd = lambda q: f"{num(q['maxDD_pct'], 1)} % ({date(q['maxDD_date'])})"
    return [
        ['Річна волатильність, % (у ковзному річному вікні)'] + [vol(s[a]) for a in ASSETS],
        ['Найбільше просідання'] + [dd(s[a]) for a in ASSETS],
    ]


# ================================================================ розділ 2
@table('2.1')
def t2_1():
    """Емпірична база (01_data.py: data/quality.json)."""
    q = json.load(open(R2 / 'data' / 'quality.json', encoding='utf-8'))
    src = {
        'SPX': 'Yahoo Finance, ^GSPC, ціна закриття',
        'BTC': 'Coin Metrics (до 16.09.2014), Yahoo Finance (з 17.09.2014), ціна закриття',
        'BRENT': 'U.S. EIA, RBRTE (Europe Brent Spot Price FOB), версія 16.09.2026',
    }
    cal = {'SPX': 'торгові дні NYSE', 'BTC': 'календарні дні', 'BRENT': 'торгові дні ринку Brent'}
    gaps = lambda x: (
        'немає' if x['n_gaps'] == 0 else f"{x['n_gaps']} > {x['gaps_gt']} дн. (найбільший — {x['max_gap_days']} дн.)"
    )
    items = [
        ('Джерело', lambda a, x: src[a]),
        ('Період', lambda a, x: f"{date(x['start'])}–{date(x['end'])}"),
        ('Календар', lambda a, x: cal[a]),
        ('Спостережень', lambda a, x: thousands(x['n'])),
        ('Ширина вікна W, днів', lambda a, x: str(x['W'])),
        ('Кількість вікон', lambda a, x: thousands(x['windows'])),
        ('σ денних лог-доходностей, %', lambda a, x: num(100 * x['sd_daily_logret'], 2)),
        ('Мінімальна денна доходність, %', lambda a, x: f"{num(x['min_ret_pct'], 1)} ({date(x['min_ret_date'])})"),
        ('Максимальна денна доходність, %', lambda a, x: f"{num(x['max_ret_pct'], 1)} ({date(x['max_ret_date'])})"),
        (
            'Дублікати / пропуски / непозитивні ціни',
            lambda a, x: f"{x['duplicates']} / {x['missing']} / {x['nonpositive']}",
        ),
        ('Розриви календаря', lambda a, x: gaps(x)),
        ('Нульові зміни ціни, %', lambda a, x: num(100 * x['zero_ret_share'], 2)),
        ('Доходності з |робастною z| > 10', lambda a, x: str(x['n_extreme_robust10'])),
    ]
    rows = [[lab] + [fn(a, q[a]) for a in ASSETS] for lab, fn in items]
    o, v = q['BTC']['overlap_coinmetrics_yahoo'], q['BRENT']['eia_vintages']
    years = sorted(int(y) for y in v['only_in_old_years'])
    rows.append(
        [
            'Узгодженість джерел',
            '—',
            f"Coin Metrics і Yahoo на 17.09.2014–30.09.2026: медіанна розбіжність цін {num(o['median_abs_rel_diff_pct'], 2)} %, "
            f"кореляція доходностей {num(o['corr_log_returns'], 3)}",
            f"поточна версія EIA (13.10.2026) не містить {v['only_in_old']} спостережень {years[0]}–{years[-1]} рр.; "
            f"на {thousands(v['common'])} спільних датах значення збігаються",
        ]
    )
    return rows


def catalog():
    """Каталог головних подій (05_finalize.py)."""
    dates = ['peak', 'trough', 't0', 't1', 'trigger_date']
    m = pd.read_csv(EV / 'catalog_main_final.csv', parse_dates=dates)
    m['no'] = m.event_id.str.split('-').str[1].astype(int)
    return m


@table('2.2')
def t2_2():
    """Каталог головних подій; остання графа — відповідність каталогам попередніх праць (events/prev_catalogs.csv)."""
    m = catalog()
    prev = pd.read_csv(EV / 'prev_catalogs.csv', parse_dates=['start', 'end'])
    market = {'SPX': 'DJIA', 'BTC': 'BTC', 'BRENT': 'WTI'}
    cls = {'crash': 'крах', 'critical': 'критична'}
    ori = {'endogenous': 'ендогенна', 'exogenous': 'екзогенна', 'mixed': 'змішана', 'undetermined': 'невизначена'}
    tol = pd.Timedelta(3, unit='D')
    rows = []
    for a in ASSETS:
        rows.append([NAME[a]] + [''] * 11)
        for r in m[m.asset == a].sort_values('no').itertuples():
            pv = prev[(prev.market == market[a]) & (prev.start <= r.t1 + tol) & (prev.end >= r.t0 - tol)]
            old = (
                ', '.join(f"{int(e.no)} ({'кр.' if e.old_class == 'crash' else 'крит.'})" for e in pv.itertuples())
                or '—'
            )
            trig = f"{date(r.trigger_date)}: {r.description_uk}" if r.decision == 'yes' else '—'
            p = '—' if pd.isna(r.p) else num(r.p, 3) + ('*' if r.bubble2 else '')
            rows.append(
                [r.event_id, date(r.peak), f'{date(r.t0)}–{date(r.t1)}', str(int(r.T)), num(r.drop_pct, 1), num(r.z, 2)]
                + [num(r.m3, 1), cls[r.cls], p, trig, ori[r.origin], old]
            )
    return rows


def similarity_table(part, title_of):
    """Табл. 2.7 і 2.11: частка подій (%), для яких величина виходить за 5-й або 95-й процентиль спокійних точок відліку:
    зміна перед подією / реакція; стрілка — переважний напрям реакції (71_event_stats.py, 67_event_profiles.py)."""
    e = csv(VAL / 'ch22_event_stats.csv')
    g = pd.read_csv(VAL / 'ch22_simgroups.csv', dtype={'part': str})
    g = g[g.part == part]

    def arrow(s):
        o = s[s.out_react]
        if len(o) < 2:
            return ''
        up = (o.react > 0).mean()
        return ' ↑' if up >= 2 / 3 else ' ↓' if up <= 1 / 3 else ' ↕'

    def row(label, unit):
        cells = []
        for a in ASSETS + [None]:
            s = e[(e.unit == unit) & ((e.asset == a) if a else True)]
            cells.append(f'{100 * s.out_pre.mean():.0f} / {100 * s.out_react.mean():.0f}{arrow(s)}')
        return [label] + cells

    rows = []
    for k in [k for k in dict.fromkeys(g.group) if not k.startswith('X')]:
        sub = g[g.group == k]
        rows.append(row(f'{k} {sub.group_name.iloc[0]} ({len(sub)})', k))
    rows.append(['Окремі показники', '', '', '', ''])
    single = g[g.group.str.startswith('X')]
    return rows + [row(f'{ind_label(c)} ({title_of[p]})', c) for c, p in zip(single.indicator, single.paradigm)]


@table('2.7')
def t2_7():
    """Групи схожості G1–G6."""
    return similarity_table('2.2', {'ENT': 'ентропія', 'MF': 'MF-DFA'})


@table('2.11')
def t2_11():
    """Групи схожості G7–G9."""
    return similarity_table('2.3', {'RQA': 'RQA', 'NVG': 'граф видимості'})


def auc_table(groups, p_digits, ua=False):
    """Табл. 2.8 і 2.12: AUC зміни перед подією, p після поправки БХ, HR − FAR сигнального правила (40_validation_run.py)."""
    m = csv(VAL / 'results_main.csv')
    m = m[m.group == 'all'].set_index(['asset', 'indicator'])
    lead = csv(VAL / 'results_leadtime.csv').set_index(['asset', 'indicator'])
    rows = []
    for title, names in groups:
        rows.append([title] + [''] * 9)
        for c in names:
            cells = [ind_label(c, ua)]
            for a in ASSETS:
                r, s = m.loc[(a, c)], lead.loc[(a, c)]
                cells += [
                    num(r.auc) + ('*' if r.p_shift < 0.05 else ''),
                    num(r.p_bh, p_digits),
                    num(s.HR_test - s.FAR_test),
                ]
            rows.append(cells)
    return rows


@table('2.8')
def t2_8():
    """Ентропійні і мультифрактальні показники на окремих ринках."""
    return auc_table([('Ентропійні', ENT), ('Мультифрактальні', MF)], 3)


@table('2.12')
def t2_12():
    """Міри рекурентного аналізу і графа видимості на окремих ринках."""
    return auc_table([('Рекурентний аналіз', RQA), ('Граф видимості', NVG)], 2, ua=True)


def mark(auc, p, p_bh=None):
    """AUC з позначкою: † — значуще після поправки БХ, * — p < 0,05 без поправки."""
    return num(auc) + ('†' if p_bh is not None and p_bh < 0.05 else '*' if p < 0.05 else '')


def by_event_type():
    """Дані табл. 2.9 і Г.9: об'єднана вибірка за типами подій, різниця походження, події з бульбашкою і без неї."""
    po = csv(VAL / 'results_pooled.csv')
    bu = csv(VAL / 'bubble_groups.csv')
    po = po[po.level == 'raw'].set_index(['indicator', 'group'])
    bu = bu[bu.level == 'raw'].set_index(['indicator', 'group'])
    return po, csv(VAL / 'results_origin_diff_A.csv').set_index('indicator'), bu


@table('2.9')
def t2_9():
    """Чутливість до типу події: представники груп схожості та окремі показники."""
    po, od, bu = by_event_type()
    cl = csv(VAL / 'ch22_clusters.csv')
    sg = csv(VAL / 'ch22_simgroups.csv').set_index('indicator').group.replace({'X1': 'окр.', 'X2': 'окр.'})
    names = [c for c in ENT + MF if c in set(cl[cl.representative].indicator) | {'dAlpha', 'hFI', 'AlphaCF', 'Carea'}]
    rows = []
    for c in sorted(names, key=lambda c: (sg[c], (ENT + MF).index(c))):
        types = [mark(po.loc[(c, g), 'auc'], po.loc[(c, g), 'p_shift']) for g in ('crash', 'critical', 'endo', 'exo')]
        diff = [num(od.loc[c, 'auc_endo_minus_exo']), num(od.loc[c, 'p_bh'], 3)]
        bub = [mark(*bu.loc[(c, g), ['auc', 'p_shift', 'p_bh']]) for g in ('bubble', 'no_bubble')]
        rows.append([ind_label(c), sg[c]] + types + diff + bub)
    return rows


# ---------------------------------------------------------------- додаток Г
@table('Г.1')
def tg_1():
    """Цільова функція J на сітці параметрів виділення подій (03_calibrate.py)."""
    a = csv(EV / 'calib_A_detection.csv')
    rows = []
    for t in (3, 5):
        pv = a[a.tmin == t].pivot_table(index='eps0', columns='zk', values='J')
        rows += [[str(t), num(e, 1)] + [num(v, 3) for v in pv.loc[e]] for e in pv.index]
    return blank_repeats(rows)


@table('Г.2')
def tg_2():
    """Узгодженість класів: вісім найкращих із 49 конфігурацій."""
    b = csv(EV / 'calib_B_class.csv').sort_values(['kappa_macro', 'zc', 'Tc'], ascending=[False, True, True])
    cols = ['SPX_kappa', 'BTC_kappa', 'BRENT_kappa', 'kappa_macro', 'acc_macro']
    return [[num(r.zc, 1), str(int(r.Tc))] + [num(r[c], 2) for c in cols] for _, r in b.head(8).iterrows()]


@table('Г.3')
def tg_3():
    """Чутливість до мінімального інтервалу між головними подіями."""
    rows = []
    for _, r in csv(EV / 'calib_C_L.csv').iterrows():
        n = [f"{int(r[a + '_mains'])} ({int(r[a + '_crash_mains'])})" for a in ASSETS]
        rows.append([f'{num(r.Lmult, 1)}·W'] + n + [f"{100 * r[a + '_recall_main']:.0f}" for a in ASSETS])
    return rows


@table('Г.4')
def tg_4():
    """Відтворення каталогів попередніх праць (06_tables.py: events/prev_match_detail.csv)."""
    d = csv(EV / 'prev_match_detail.csv')
    outside = d.reason.str.startswith('поза періодом')
    target = {'DJIA': 'S&P 500', 'BTC': 'BTC-USD', 'WTI': 'Brent'}
    share = lambda s: f'{int(s.sum())} ({100 * s.mean():.0f})'
    rows = []
    for c, t in target.items():
        g0 = d[d.catalog == c]
        g = g0[~outside[g0.index]]
        hit, miss, crash = g[g.matched], g[~g.matched], g[g.old_class == 'crash']
        low = int(miss.reason.str.contains('< z_k').sum())
        rows.append(
            [f'{c} → {t}', f'{len(g0)} ({len(g0) - len(g)})', str(len(g)), share(g.matched), share(g.matched_main)]
            + [
                f'{int(crash.matched.sum())} з {len(crash)}',
                f'{int((hit.old_class == hit.new_cls).sum())} з {len(hit)}',
            ]
            + [f'{low} / {len(miss) - low}']
        )
    return rows


@table('Г.5')
def tg_5():
    """Відтворення кожної події каталогів попередніх праць."""
    d = csv(EV / 'prev_match_detail.csv')
    cls = {'crash': 'крах', 'critical': 'критична'}

    def reason(s):
        if s.startswith('відтворено як головну'):
            return 'головна подія'
        if s.startswith('відтворено як супутню'):
            return 'супутня подія (у межах L від сильнішої)'
        if s.startswith('поза періодом'):
            return 'поза періодом (немає повного вікна W)'
        return (
            'z_{max} < z_{k}' if '< z_k' in s else 'входить до довшого просідання з інтенсивнішим ядром поза інтервалом'
        )

    rows = []
    for c, t in (('DJIA', 'S&P 500'), ('BTC', 'BTC-USD'), ('WTI', 'Brent')):
        rows.append(['', f'{c} → {t}'] + [''] * 5)
        for r in d[d.catalog == c].sort_values('no').itertuples():
            rows.append(
                [
                    str(r.no),
                    f'{date(r.start)}–{date(r.end)}',
                    num(r.old_pct, 1),
                    cls[r.old_class],
                    reason(str(r.reason)),
                ]
                + [cls.get(r.new_cls, '—'), num(r.z_max_interval, 2)]
            )
    return rows


@table('Г.6')
def tg_6():
    """Розподіл головних подій за інтенсивністю і походженням."""
    m = catalog()
    ori = ['endogenous', 'exogenous', 'mixed', 'undetermined']
    count = lambda g: [str(int((g.origin == o).sum())) for o in ori] + [str(len(g))]
    rows = []
    for a in ASSETS:
        g = m[m.asset == a]
        rows.append([NAME[a], 'крахи'] + count(g[g.cls == 'crash']))
        rows.append(['', 'критичні'] + count(g[g.cls == 'critical']))
        rows.append(['', 'разом'] + count(g))
    return rows + [['Усього', ''] + count(m)]


GROUPS78 = [('Ентропійні', ENT), ('Мультифрактальні', MF), ('Рекурентний аналіз', RQA), ('Граф видимості', NVG)]


@table('Г.7')
def tg_7():
    """Сигнальне правило на другій половині подій: HR, FAR, NSR, час випередження."""
    lead = csv(VAL / 'results_leadtime.csv').set_index(['asset', 'indicator'])
    day = lambda x: str(int(np.floor(x + 0.5)))
    rows = []
    for title, names in GROUPS78:
        rows.append([title] + [''] * 12)
        for c in names:
            cells = [ind_label(c)]
            for a in ASSETS:
                r = lead.loc[(a, c)]
                if pd.isna(r.HR_test):
                    cells += ['—'] * 4
                    continue
                ell = '—' if pd.isna(r.lead_median) else f'{day(r.lead_median)} [{day(r.lead_q1)}; {day(r.lead_q3)}]'
                cells += [neg0(r.HR_test), neg0(r.FAR_test), neg0(r.NSR_test), ell]
            rows.append(cells)
    return rows


@table('Г.8')
def tg_8():
    """Перевірки чутливості S1–S9 (41_sensitivity.py, 70_levelA_extra.py)."""
    what = {
        'S1': 'передкризове вікно H = 40 днів',
        'S2': 'передкризове вікно H = 20 днів',
        'S3': 'точка відліку в піку перед падінням',
        'S4a': 'каталог з параметрами ε_{0} = 3; T_{min} = 3; z_{k} = 2,75',
        'S4b': 'каталог з параметрами ε_{0} = 2,5; T_{min} = 5; z_{k} = 2,5',
        'S5': 'лише вікна без кваліфікованих падінь перед точкою відліку',
        'S6': 'τ Кендалла замість зміни Δ',
        'S7': 'MF-DFA з лінійними масштабами (лише 17 мультифрактальних показників)',
        'S8': 'ряд BTC-USD з 17.09.2014',
    }

    def cell(df, a):
        x = df[(df.asset == a) & df.indicator.isin(ALL78)]
        if x.empty:
            return '—'
        sig = [ind_label(c) for c in x[x.p_bh < 0.05].indicator]
        return f"{int(x.n_e.iloc[0])} / {len(sig)}" + (f" ({', '.join(sig)})" if sig else '')

    m = csv(VAL / 'results_main.csv')
    rows = [['—', 'основний варіант'] + [cell(m[m.group == 'all'], a) for a in ASSETS]]
    for k, title in what.items():
        s = csv(VAL / f'sens_{k[:2]}.csv')
        rows.append([k, title] + [cell(s[s.tag == k], a) for a in ASSETS])
    s9 = csv(VAL / 'sens_S9_A.csv')
    s9 = s9[s9.indicator.isin(ALL78)]
    n = lambda g: int(s9[s9.group == g].n_e.iloc[0])
    k = lambda g: int((s9[s9.group == g].p_bh < 0.05).sum())
    text = f"ендогенні ({n('endo')}) — {k('endo')}; екзогенні ({n('exo')}) — {k('exo')}; різниця — {k('endo−exo')}"
    return rows + [['S9', 'неоднозначні тригери (13) як екзогенні; об’єднана вибірка трьох ринків', text, '', '']]


@table('Г.9')
def tg_9():
    """AUC за типами подій для всіх 78 індикаторів."""
    po, od, bu = by_event_type()
    rows = []
    for title, names in GROUPS78:
        rows.append([title] + [''] * 8)
        for c in names:
            types = [mark(*po.loc[(c, g), ['auc', 'p_shift', 'p_bh']]) for g in ('crash', 'critical', 'endo', 'exo')]
            diff = [neg0(od.loc[c, 'auc_endo_minus_exo']), neg0(od.loc[c, 'p_bh'], 3)]
            bub = [mark(*bu.loc[(c, g), ['auc', 'p_shift', 'p_bh']]) for g in ('bubble', 'no_bubble')]
            rows.append([ind_label(c)] + types + diff + bub)
    return rows


# ================================================================ розділ 3: специфікація
def ch31():
    """Числа підрозділу 3.1 (53_ch31_numbers.py)."""
    return json.load(open(AN3 / 'ch31_numbers.json', encoding='utf-8'))


@table('3.2')
def t3_2():
    """Параметри розмітки, частки відкинутих днів і класу +1."""
    lab = ch31()['labels']
    cal, st, te = (pd.DataFrame(lab[k]) for k in ('cal', 'stats', 'test'))
    st = st[st.part == 'валідаційні відрізки']
    rows = []
    for a in ASSETS:
        for h in HS:
            pick = lambda d, col: [d[(d.asset == a) & (d.h == h) & (d.label == k)][col].iloc[0] for k in LABELS]
            c = cal[(cal.asset == a) & (cal.h == h)].iloc[0]
            pct = lambda v: ' / '.join(f'{100 * x:.0f}' for x in v)
            rows.append(
                [NAME[a], str(h), f'{num(c.c)} / {num(c.k)} / {num(c.t, 1)}', pct(pick(st, 'drop'))]
                + [pct(pick(te, 'share_neutral')), pct(pick(te, 'share_up'))]
            )
    return blank_repeats(rows)


@table('3.3')
def t3_3():
    """Статистики ln RV."""
    v = pd.DataFrame(ch31()['lnrv'])
    rows = []
    for a in ASSETS:
        for h in HS:
            r = v[(v.asset == a) & (v.h == h)].iloc[0]
            vol = ' / '.join(num(r['vol_' + p], 1) for p in ('train', 'val', 'test'))
            sd = ' / '.join(num(r['sd_' + p]) for p in ('train', 'val', 'test'))
            rows.append([NAME[a], str(h), vol, sd, num(r.ac_h_train)])
    return blank_repeats(rows)


@table('3.4')
def t3_4():
    """Лише кількість параметрів мереж, тис. (54_net_params.py), для S&P 500 і напряму."""
    p = json.load(open(AN3 / 'ch31_params.json', encoding='utf-8'))
    k = lambda m, i: f'{p[m][i][2] / 1000:,.0f}'.replace(',', ' ')
    rows = [[model_label(m), f'{k(m, 0)} / {k(m, 1)}'] for m in HYB]
    return rows + [[model_label(m), f'— / {k(m, 1)}'] for m in REF]


@table('3.5')
def t3_5():
    """Схема валідації: межі, буфер, обсяги, події."""
    n = ch31()
    p, ev = n['parts'], n['events']
    items = [
        ('Вибірка (днів)', lambda a: f"{date(p[a]['first'])}–{date(p[a]['last'])} ({thousands(p[a]['n'])})"),
        (
            'Валідаційні відрізки (5 × M)',
            lambda a: f"5 × {p[a]['folds'][0]['n']}: {date(p[a]['folds'][0]['start'])}–{date(p[a]['folds'][4]['end'])}",
        ),
        (
            'Відкладений тест, 20 % (днів)',
            lambda a: f"{date(p[a]['test_start'])}–{date(p[a]['last'])} ({thousands(p[a]['test_n'])})",
        ),
        ('Буфер B (3.24), днів', lambda a: '301'),
        (
            'Навчальна частина: 1-й відрізок / статична модель / останній річний блок, днів',
            lambda a: ' / '.join(
                thousands(v)
                for v in (p[a]['folds'][0]['train_n'], p[a]['static_train_n'], p[a]['blocks'][-1]['train_n'])
            ),
        ),
        ('Кінець навчальних даних статичної моделі', lambda a: date(p[a]['static_train_end'])),
        (
            'Річні блоки тесту (днів)',
            lambda a: f"{len(p[a]['blocks'])} ({p[a]['blocks'][0]['n']}, останній {p[a]['blocks'][-1]['n']})",
        ),
        (
            'Днів 5-го відрізка в оцінюванні: h ≤ 21 / 42 / 63',
            lambda a: ' / '.join(str(p[a]['fold5_eval'][k]) for k in ('5', '42', '63')),
        ),
        (
            'Днів тесту з визначеною ціллю: h = 5 / 63',
            lambda a: ' / '.join(thousands(p[a]['test_defined'][k]) for k in ('5', '63')),
        ),
        ('Головні події каталогу на валідації', lambda a: ', '.join(e[0] for e in ev[a]['val'])),
        (
            'Головні події каталогу в тесті',
            lambda a: ', '.join(f'{e[0]} ({e[1][5:7]}.{e[1][:4]})' for e in ev[a]['test']),
        ),
    ]
    return [[lab] + [fn(a) for a in ASSETS] for lab, fn in items]


# ================================================================ розділ 3: прогноз напряму
def dir_metrics():
    """Метрики тесту для напряму: щорічне перенавчання, набори T + E і T + E + C (a41_dir.py)."""
    m = csv(AN3 / 'dir_metrics.csv')
    return m[(m.variant == 'wf') & m.kind.isin(['ml', 'hyb', 'ref']) & m.fs.isin(['TE', 'TEC'])]


CLASS_ROWS = [
    ('класичні', 'ml', 'TE'),
    ('', 'ml', 'TEC'),
    ('гібридні', 'hyb', 'TE'),
    ('', 'hyb', 'TEC'),
    ('еталонні', 'ref', 'TEC'),
]


@table('3.10')
def t3_10():
    """Медіани ROC-AUC за розмітками і моделями класу."""
    m, nv = dir_metrics(), csv(AN3 / 'dir_naive.csv')
    rows = []
    for a in ASSETS:
        mom = [nv[(nv.asset == a) & (nv.h == h) & (nv.rule == f'моментум {h} днів')].auc.median() for h in HS]
        med = lambda kind, fs, col: [
            m[(m.asset == a) & (m.h == h) & (m.kind == kind) & (m.fs == fs)][col].median() for h in HS
        ]
        rows.append([NAME[a], 'моментум', '—'] + [num(v, 3) for v in mom])
        rows += [['', n, FEATS[fs]] + [num(v, 3) for v in med(kind, fs, 'auc')] for n, kind, fs in CLASS_ROWS]
        rows.append(['', 'класичні, валідація', FEATS['TEC']] + [num(v, 3) for v in med('ml', 'TEC', 'val')])
    return rows


def rule_cell(n_up, n_down, med, conclusion, up, down):
    """Клітинка табл. 3.11 і 3.15: покращень / погіршень; медіана різниці; стрілка — висновок за правилом протоколу."""
    return f'{int(n_up)} / {int(n_down)}; {num(med, 3, True)}' + (
        ' ↑' if conclusion == up else ' ↓' if conclusion == down else ''
    )


@table('3.11')
def t3_11():
    """H6, напрям: висновок для 90 наборів «клас × актив × розмітка × горизонт»."""
    r = csv(AN3 / 'dir_h6_rules.csv').set_index(['cls', 'asset', 'label', 'h'])
    rows = []
    for cls, title in (('класичні', 'класичні (7)'), ('гібридні', 'гібридні (4)')):
        for a in ASSETS:
            for lab in LABELS:
                cells = []
                for h in HS:
                    x = r.loc[(cls, a, lab, h)]
                    cells.append(rule_cell(x.n_better, x.n_worse, x.median_d, x.conclusion, 'приріст', 'погіршення'))
                rows.append([title, NAME[a], lab] + cells)
    for i, r_ in enumerate(rows):
        if i % 9:
            r_[0] = ''
        if i % 3:
            r_[1] = ''
    return rows


@table('3.12')
def t3_12():
    """H10 (методи розмітки) і H11 (щорічне перенавчання), напрям."""
    h10, s11, d11, u11 = (csv(AN3 / f) for f in ('dir_h10.csv', 'h11_summary.csv', 'h11_desc.csv', 'dir_h11.csv'))
    metrics = [('auc', 'ROC-AUC'), ('mcc', 'MCC'), ('sharpe', 'коефіцієнт Шарпа'), ('ann_ret', 'річна дохідність')]
    rows = [['а) розмітка (H10)', 'медіана різниці (p_{Холм})', '', '', '']]
    for cls, n in (('класичні', 105), ('гібридні', 60)):
        for i, (m, title) in enumerate(metrics):
            cells = []
            for pair in ('FH−TB', 'FH−TS', 'TB−TS'):
                x = h10[(h10.cls == cls) & (h10.metric == m) & (h10.pair == pair)].iloc[0]
                cells.append(f'{num(x.median_diff, 3, True)} ({pval(x.p_holm)})')
            rows.append([f'{cls} ({n})' if i == 0 else '', title] + cells)
    rows.append(['б) перенавчання (H11)', 'вибірка (одиниць)', 'медіана ΔAUC', 'частка покращень, %', 'p'])
    for cls in ('класичні', 'гібридні'):
        x = s11[(s11.task == 'напрям') & (s11.cls == cls)].iloc[0]
        rows.append(
            [
                cls,
                f'усі ({int(x.n_units)})',
                num(x.median_d, 4, True),
                f'{100 * x.share_improve:.0f}',
                f'{pval(x.p_holm)} (Холм)',
            ]
        )
        for a in ASSETS:
            q = d11[(d11.task == 'напрям') & (d11.cls == cls) & (d11.by == 'asset') & (d11.value == a)].iloc[0]
            share = (u11[(u11.cls == cls) & (u11.asset == a)].d > 0).mean()
            rows.append(
                ['', f'{NAME[a]} ({int(q.n_units)})', num(q.median_d, 4, True), f'{100 * share:.0f}', pval(q.p)]
            )
    return rows


def buy_hold():
    """Купівля й утримання на тесті (dir_naive.csv)."""
    nv = csv(AN3 / 'dir_naive.csv')
    return nv[nv.rule == 'купівля й утримання'].groupby('asset').first()


@table('3.13')
def t3_13():
    """Стратегія за прогнозом напряму, h = 14 (a43_econ.py)."""
    m, bh, dsr = dir_metrics(), buy_hold(), csv(AN3 / 'dsr_dir.csv')
    word = {'ml': 'класична', 'hyb': 'гібридна', 'ref': 'еталонна'}
    rows = []
    for a in ASSETS:
        b, d = bh.loc[a], dsr[(dsr.asset == a) & (dsr.h == 14)]
        best = d[d.strategy == 'купівля й утримання'].dsr.max()
        rows.append(
            [NAME[a], 'купівля й утримання', '—', num(b.sharpe), '—', num(100 * b.mdd, 0), '100', '—', num(best)]
        )
        for title, kind, fs in CLASS_ROWS:
            g = m[(m.asset == a) & (m.h == 14) & (m.kind == kind) & (m.fs == fs)]
            best = d[d.strategy.str.startswith(word[kind]) & d.strategy.str.endswith(' ' + fs)].dsr.max()
            rows.append(
                [
                    '',
                    title,
                    FEATS[fs],
                    f'{num(g.sharpe.median())} ({num(g.sharpe.max())})',
                    f'{int((g.sharpe > b.sharpe).sum())} з {len(g)}',
                ]
                + [
                    num(100 * g.mdd.median(), 0),
                    num(100 * g.in_mkt.median(), 0),
                    num(g.turnover.median(), 0),
                    num(best),
                ]
            )
    return rows


# ================================================================ розділ 3: прогноз волатильності
def vol_metrics():
    """Метрики тесту для волатильності, щорічне перенавчання (a42_vol.py)."""
    m = csv(AN3 / 'vol_metrics.csv')
    m = m[m.variant == 'wf'].copy()
    m['fs'] = m.fs.fillna('')
    return m


@table('3.14')
def t3_14():
    """QLIKE баз і класів моделей: медіана (найменше значення)."""
    m = vol_metrics()
    rows = []
    for a in ASSETS:
        x = m[m.asset == a]
        for b in BASES:
            v = x[(x.kind == 'base') & (x.model == b)].set_index('h').qlike
            rows.append([NAME[a] if b == 'HAR' else '', model_label(b), '—'] + [num(v[h], 3) for h in HS])
        for title, kind, fs in CLASS_ROWS:
            g = x[(x.kind == kind) & (x.fs == fs)].groupby('h').qlike
            rows.append(['', title, FEATS[fs]] + [f'{num(g.median()[h], 3)} ({num(g.min()[h], 3)})' for h in HS])
    return rows


@table('3.15')
def t3_15():
    """H6 і H12, волатильність."""
    h6, h12 = csv(AN3 / 'vol_h6_summary.csv'), csv(AN3 / 'vol_h12_summary.csv')
    rows = []
    for title, base in (
        ('H6: T + E + C проти T + E', None),
        ('H12: проти HAR', 'HAR'),
        ('H12: проти HAR + VIX', 'HARVIX'),
        ('H12: проти GARCH(1, 1)-t', 'GARCH'),
    ):
        d = h6 if base is None else h12[h12.base == base]
        up, down = ('приріст', 'погіршення') if base is None else ('ML точніші', f'{base} точніший')
        for i, cls in enumerate(('класичні', 'гібридні')):
            for j, a in enumerate(ASSETS):
                cells = []
                for h in HS:
                    x = d[(d.cls == cls) & (d.asset == a) & (d.h == h)].iloc[0]
                    cells.append(rule_cell(x.n_better_sig, x.n_worse_sig, x.median_d, x.conclusion, up, down))
                rows.append([title if i + j == 0 else '', cls if j == 0 else '', NAME[a]] + cells)
    return rows


@table('3.16')
def t3_16():
    """Найкращі за валідацією моделі класів, різниці з 95 % ДІ, розмір MCS."""
    p, mcs = csv(AN3 / 'vol_h9_pairs.csv').set_index(['asset', 'h']), csv(AN3 / 'vol_mcs.csv')
    rows = []
    for a in ASSETS:
        for h in HS:
            r = p.loc[(a, h)]
            best = [f'{model_label(r["best_" + k])} {num(r["q_" + k], 3)}' for k in ('ml', 'hyb', 'ref')]
            diff = [interval(r[k], r[k + '_lo'], r[k + '_hi'], sign=True) for k in ('dd', 'hyb_vs_ml', 'hyb_vs_ref')]
            rows.append([NAME[a], str(h)] + best + diff + [str(int(mcs[(mcs.asset == a) & (mcs.h == h)].in_mcs.sum()))])
    return blank_repeats(rows)


@table('3.17')
def t3_17():
    """Цільове управління волатильністю, h = 14."""
    e, d = csv(AN3 / 'econ_vol.csv'), csv(AN3 / 'dsr_vol.csv').set_index(['asset', 'h', 'strategy'])
    e = e[(e.h == 14) & (e.cost_mult == 1.0)]

    def split(s):
        p = s.split()
        return (
            (s, '—')
            if len(p) != 3 or p[0] not in ('класична', 'гібридна')
            else (f'{p[0]} ({model_label(p[1])})', FEATS[p[2]])
        )

    rows = []
    for a in ASSETS:
        for r in e[e.asset == a].itertuples():
            title, fs = split(r.strategy)
            rows.append(
                [
                    NAME[a],
                    title,
                    fs,
                    num(100 * r.ann_ret, 1),
                    num(100 * r.ann_vol, 1),
                    num(r.sharpe),
                    num(100 * r.mdd, 0),
                ]
                + [num(r.mean_w), num(d.loc[(a, 14, r.strategy), 'dsr'])]
            )
    return blank_repeats(rows)


# ---------------------------------------------------------------- додаток Е
def per_model(rows_of, better):
    """Табл. Е.1, Е.4, Е.5: рядки «модель × горизонт» з 95 % ДІ і стрілкою значущої зміни."""
    rows = []
    for title, frame, models in rows_of:
        rows.append([title] + [''] * 5)
        frame = frame.set_index(['model', 'h'])
        for m in models:
            cells = []
            for h in HS:
                r = frame.loc[(m, h)]
                cells.append(interval(r.d, r.ci_lo, r.ci_hi) + better(r))
            rows.append([model_label(m)] + cells)
    return rows


@table('Е.1')
def te_1():
    """H6, напрям: ΔAUC кожної моделі."""
    d = csv(AN3 / 'dir_h6.csv')
    arrow = lambda r: '' if r.q_bh >= 0.05 else '↑' if r.d > 0 and r.dm < 0 else '↓' if r.d < 0 and r.dm > 0 else ''
    sets = [(f'{NAME[a]}, {l}', d[(d.asset == a) & (d.label == l)], ML_DIR + HYB) for a in ASSETS for l in LABELS]
    return per_model(sets, arrow)


@table('Е.2')
def te_2():
    """H8, напрям: внесок груп індикаторів, медіани за класичними моделями."""
    s = csv(AN3 / 'dir_h8_summary.csv').set_index(['asset', 'h', 'label', 'type', 'group'])
    mk = {'внесок є': '↑', 'група погіршує': '↓'}
    rows = []
    for a in ASSETS:
        rows.append([NAME[a]] + [''] * 9)
        for l in LABELS:
            for h in HS:
                x = [s.loc[(a, h, l, t, g)] for t in ('додавання', 'вилучення') for g in ('ENT', 'MF', 'RQA', 'NVG')]
                rows.append(
                    [l if h == 5 else '', str(h)] + [num(r.median_d, 3, True) + mk.get(r.conclusion, '') for r in x]
                )
    return rows


@table('Е.3')
def te_3():
    """Економічні показники за прогнозом напряму на всіх горизонтах."""
    m, bh = dir_metrics(), buy_hold()
    dsr, pbo = csv(AN3 / 'dsr_dir.csv'), csv(AN3 / 'pbo_dir.csv').set_index(['asset', 'h', 'label']).pbo
    rows = []
    for a in ASSETS:
        for h in HS:
            cells = []
            for _, kind, fs in CLASS_ROWS:
                g = m[(m.asset == a) & (m.h == h) & (m.kind == kind) & (m.fs == fs)]
                cells.append(f"{neg0(g.sharpe.median())} ({int((g.sharpe > bh.loc[a, 'sharpe']).sum())} з {len(g)})")
            d = dsr[(dsr.asset == a) & (dsr.h == h) & (dsr.strategy != 'купівля й утримання')]
            first = f"{NAME[a]} ({num(bh.loc[a, 'sharpe'])})" if h == 5 else ''
            rows.append([first, str(h)] + cells + [num(d.dsr.max()), ' / '.join(num(pbo[(a, h, l)]) for l in LABELS)])
    return rows


@table('Е.4')
def te_4():
    """H6, волатильність: ΔQLIKE кожної моделі."""
    d = csv(AN3 / 'vol_h6.csv')
    arrow = lambda r: '' if r.q_bh >= 0.05 else '↑' if r.d < 0 else '↓'
    return per_model([(NAME[a], d[d.asset == a], ML_VOL + HYB) for a in ASSETS], arrow)


@table('Е.5')
def te_5():
    """H12: різниця QLIKE моделей з T + E і економетричних баз."""
    d = csv(AN3 / 'vol_h12.csv')
    arrow = lambda r: '' if r.p_holm >= 0.05 else '↑' if r.d < 0 else '↓'
    sets = [
        (f'{NAME[a]}, відносно {model_label(b)}', d[(d.asset == a) & (d.base == b)], ML_VOL + HYB)
        for a in ASSETS
        for b in BASES[:3]
    ]
    return per_model(sets, arrow)


@table('Е.6')
def te_6():
    """Нахил регресії Мінсера–Зарновіца."""
    m = vol_metrics()
    rows = []
    for a in ASSETS:
        for h in HS:
            x = m[(m.asset == a) & (m.h == h)]
            base = [x[x.model == b].iloc[0] for b in BASES[:3]]
            cells = [neg0(r.mz_b) + ('*' if r.mz_p < 0.05 else '') for r in base]
            for k in ('ml', 'hyb', 'ref'):
                g = x[x.kind == k]
                cells.append(f'{neg0(g.mz_b.median())} ({int(round(100 * (g.mz_p < 0.05).mean()))} %)')
            rows.append([NAME[a], str(h)] + cells)
    return blank_repeats(rows)


@table('Е.7')
def te_7():
    """Оцінка Паркінсона для BTC-USD (a45_parkinson.py)."""
    rows = []
    for _, r in csv(AN3 / 'pk.csv').sort_values('h').iterrows():
        rows.append(
            [str(int(r.h)), model_label(r.model), num(r.q_model_pk, 3), num(r.q_har_pk, 3)]
            + [interval(r.dq_pk, r.ci_lo_pk, r.ci_hi_pk), num(r.p_dm_pk), num(r.dq_cc, 3, True), num(r.p_dm_cc)]
        )
    return rows


@table('Е.8')
def te_8():
    """MCS за log-loss, напрям: кількість горизонтів з п'яти."""
    d = csv(AN3 / 'dir_mcs.csv')
    n = d.groupby(['model', 'asset', 'label']).in_mcs.sum()
    order = [(m, fs) for ms in (ML_DIR, HYB) for fs in ('TE', 'TEC') for m in ms] + [(m, 'TEC') for m in REF]
    rows = []
    for m, fs in order:
        v = [int(n.loc[(f'{m}/{fs}', a, l)]) for a in ASSETS for l in LABELS]
        rows.append([model_label(m), FEATS[fs]] + [str(x) for x in v] + [str(sum(v))])
    return rows


@table('Е.9')
def te_9():
    """MCS за QLIKE, волатильність."""
    d = csv(AN3 / 'vol_mcs.csv').set_index(['model', 'asset', 'h']).in_mcs
    order = [(b, '') for b in BASES] + [(m, fs) for ms in (ML_VOL, HYB) for fs in ('TE', 'TEC') for m in ms]
    order += [(m, 'TEC') for m in REF]
    rows = []
    for m, fs in order:
        v = [bool(d.get((f'{m}/{fs}' if fs else m, a, h), False)) for a in ASSETS for h in HS]
        title = model_label(m) + (f', {FEATS[fs]}' if fs else '')
        rows.append([title] + ['+' if x else '' for x in v] + [str(sum(v))])
    return rows


@table('Е.10')
def te_10():
    """Набори, висновок для яких змінюється за DM з лагом 2h або з поправкою HLN."""
    word = {
        'ML точніші': 'моделі точніші',
        'HAR точніший': 'база точніша',
        'HARVIX точніший': 'база точніша',
        'GARCH точніший': 'база точніша',
    }
    rows = []
    for task, hyp, f in (
        ('напрям', 'H6', 'dir_h6_summary'),
        ('волатильність', 'H6', 'vol_h6_summary'),
        ('волатильність', 'H12', 'vol_h12_summary'),
    ):
        d = csv(AN3 / f'{f}.csv')
        d = d[(d.conclusion != d.conclusion_dm2h) | (d.conclusion != d.conclusion_hln)]
        for r in d.itertuples():
            h = hyp if hyp == 'H6' else f'H12 ({model_label(r.base)})'
            concl = [word.get(x, x) for x in (r.conclusion, r.conclusion_dm2h, r.conclusion_hln)]
            rows.append([task, h, r.cls, NAME[r.asset], str(r.h), getattr(r, 'label', '—')] + concl)
    return rows


# ================================================================ звірка
PRINTED = json.load(open(Path(__file__).with_name('printed_tables.json'), encoding='utf-8'))


def norm(s):
    """Приведення клітинки до вигляду для порівняння: без номерів джерел, з одним видом апострофа, тире і пробілів."""
    s = str(s).replace('\u00a0', ' ').replace("'", '’').replace('\u2212', '−')
    s = re.sub(r'\s*\[\d+(?:[,–\s]+\d+)*\]', '', s)
    s = re.sub(r'\s*–\s*', '–', s)
    return re.sub(r'\s+', ' ', s).strip()


def printed_rows(number, built):
    """Надруковані рядки; для табл. 1.4 і 3.4 — лише ті рядки і стовпці, що розраховуються."""
    rows = PRINTED[number]['rows']
    if number == '1.4':
        keys = {norm(r[0]) for r in built}
        return [r for r in rows if norm(r[0]) in keys]
    if number == '3.4':
        names = [r[0] for r in built]
        return [[norm(r[0]), r[-1]] for r in rows if norm(r[0]) in names]
    return rows


def compare(number):
    """(кількість клітинок, список розбіжностей [(рядок, стовпець, розраховано, надруковано)])."""
    b = TABLES[number]()
    p = printed_rows(number, b)
    if len(b) != len(p):
        return sum(map(len, p)), [(-1, -1, f'{len(b)} рядків', f'{len(p)} рядків')]
    n, diff = 0, []
    for i, (x, y) in enumerate(zip(b, p)):
        for j in range(max(len(x), len(y))):
            u, v = (norm(z[j]) if j < len(z) else '' for z in (x, y))
            n += 1
            if u != v:
                diff.append((i, j, u, v))
    return n, diff


def frame(number):
    """Таблиця як DataFrame з надрукованою шапкою."""
    rows = TABLES[number]()
    head = PRINTED[number]['header']
    if number == '3.4':
        head = [head[0], head[-1]]
    return pd.DataFrame(rows, columns=head)


def available(number):
    """Чи є файли результатів для таблиці."""
    try:
        TABLES[number]()
        return True
    except FileNotFoundError:
        return False


def main(argv):
    """Звірка таблиць з командного рядка; код завершення 1, якщо є розбіжності."""
    show = '--print' in argv
    want = [a for a in argv if not a.startswith('--')] or list(TABLES)
    bad = total = 0
    for k in want:
        if not available(k):
            print(f'табл. {k:5s} немає файлів результатів')
            continue
        n, diff = compare(k)
        total += n
        bad += len(diff)
        print(f'табл. {k:5s} клітинок {n:5d}, розбіжностей {len(diff)}')
        for d in diff[:10]:
            print(f'      рядок {d[0] + 1}, стовпець {d[1] + 1}: розраховано «{d[2]}», надруковано «{d[3]}»')
        if show:
            print(frame(k).to_string())
    print(f'Разом клітинок: {total}, розбіжностей: {bad}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
