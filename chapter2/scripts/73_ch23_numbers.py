"""Числа тексту підрозділу 2.3 про міри RQA і графа видимості.

1. Стабільність напряму: AUC перших і других половин подій ринку (як для ентропій і MF у підрозділі 2.2).
2. Сигнальне правило: медіани HR − FAR, кількість комбінацій без придатного сигналу, найкращі результати поза вибіркою.
3. Перевірки чутливості S1–S8 і S9 (70_levelA_extra.py): номінально значущі і значущі після поправки БХ.
4. Частки подій за межами звичайних коливань до і після початку падіння для груп G7, G8, G9 (ch22_event_stats.csv).
Вихід: validation/ch23_numbers.json і друк.
Запуск: python scripts/73_ch23_numbers.py
"""

import importlib.util, json, glob, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

R = Path(__file__).resolve().parents[1]
V = R / 'validation'


def load(name, file):
    """Імпорт скрипта з теки scripts як модуля (назви файлів починаються з цифр)."""
    spec = importlib.util.spec_from_file_location(name, R / 'scripts' / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ind = load('ind', '30_indicators.py')
vl = load('vl', '20_validation_lib.py')
vr = load('vr', '40_validation_run.py')
RQA, NVG = ind.RQA_NAMES, ind.NVG_NAMES
NAMES = RQA + NVG
H = 60
OUT = {}

# 1. стабільність напряму
st = {}
for a in vl.ASSETS:
    I, n = vr.series(a)
    calm = np.flatnonzero(vl.calm_mask(a, H, vr.A_, vr.M_, n))
    ev = vr.M_[(vr.M_.asset == a) & vr.M_.eligible].sort_values('i0').i0.values.astype(int)
    k = int(np.ceil(len(ev) / 2))
    split = ev[k - 1]
    tr_c, te_c = calm[calm <= split], calm[calm > split]
    a1, a2, b2 = [], [], []
    for c in NAMES:
        d = vl.delta_series(I[c], H)
        a1.append(vl.auc(d[ev[:k]], d[tr_c]))
        a2.append(vl.auc(d[ev[k:]], d[te_c]))
        b2.append(vl.auc(d[ev[k:]], d[calm]))
    a1, a2, b2 = map(np.array, (a1, a2, b2))
    st[a] = dict(
        agree=float(np.mean(np.sign(a1 - 0.5) == np.sign(a2 - 0.5))),
        rho=float(spearmanr(a1, a2)[0]),
        agree_common=float(np.mean(np.sign(a1 - 0.5) == np.sign(b2 - 0.5))),
        agree_RQA=float(np.mean(np.sign(a1[:15] - 0.5) == np.sign(a2[:15] - 0.5))),
        agree_NVG=float(np.mean(np.sign(a1[15:] - 0.5) == np.sign(a2[15:] - 0.5))),
    )
OUT['stability'] = st

# 2. сигнальне правило
lt = pd.read_csv(V / 'results_leadtime.csv')
lt = lt[lt.indicator.isin(NAMES)].copy()
lt['hf'] = lt.HR_test - lt.FAR_test
lt['par'] = np.where(lt.indicator.isin(RQA), 'RQA', 'NVG')
OUT['lead'] = {
    f'{a}|{p}': dict(
        hf_med=float(g.hf.median()), no_signal=int(g.hf.isna().sum()), lead_med=float(g.lead_median.median())
    )
    for (a, p), g in lt.groupby(['asset', 'par'])
}
OUT['lead_no_signal_total'] = int(lt.hf.isna().sum())
OUT['lead_n'] = int(len(lt))
best = lt.sort_values('hf', ascending=False).head(6)
OUT['lead_best'] = best[
    ['asset', 'indicator', 'HR_test', 'FAR_test', 'hf', 'NSR_test', 'lead_median', 'n_test']
].to_dict('records')

# 3. чутливість
sens = {}
for f in sorted(glob.glob(str(V / 'sens_S[1-8].csv'))):
    s = pd.read_csv(f)
    s = s[s.indicator.isin(NAMES)]
    if len(s) == 0:
        continue
    tag = Path(f).stem.replace('sens_', '')
    sens[tag] = {
        a: dict(nom=int((g.p_shift < 0.05).sum()), bh=int((g.p_bh < 0.05).sum())) for a, g in s.groupby('asset')
    }
s9 = pd.read_csv(V / 'sens_S9_A.csv')
s9 = s9[s9.indicator.isin(NAMES)]
sens['S9_A'] = {
    g: dict(nom=int((d.p_shift < 0.05).sum()), bh=int((d.p_bh < 0.05).sum()), min_pbh=float(d.p_bh.min()))
    for g, d in s9.groupby('group')
}
OUT['sens'] = sens

# 4. частки подій за межами звичайних коливань
E = pd.read_csv(V / 'ch22_event_stats.csv')
fr = {}
for u in [
    'G7',
    'G8',
    'G9',
    'WVDiv',
    'SqClust',
    'Assort',
]:  # G7 — RQA, G8 — щільність рекурентностей, G9 — граф видимості
    s = E[E.unit == u]
    fr[u] = {f'{a}': dict(pre=float(g.out_pre.mean()), react=float(g.out_react.mean())) for a, g in s.groupby('asset')}
    fr[u]['crash'] = dict(
        pre=float(s[s.cls == 'crash'].out_pre.mean()), react=float(s[s.cls == 'crash'].out_react.mean())
    )
    fr[u]['critical'] = dict(
        pre=float(s[s.cls == 'critical'].out_pre.mean()), react=float(s[s.cls == 'critical'].out_react.mean())
    )
    fr[u]['all'] = dict(pre=float(s.out_pre.mean()), react=float(s.out_react.mean()))
OUT['outband'] = fr
# ключові події: Δ̃ і Δ̃^R для G1, G2, G7 і окремих мір
keys = [
    'SPX-23',
    'SPX-31',
    'SPX-36',
    'SPX-42',
    'BTC-05',
    'BTC-15',
    'BTC-18',
    'BTC-24',
    'BRENT-02',
    'BRENT-15',
    'BRENT-16',
    'BRENT-17',
]
units = [
    'G7',
    'G8',
    'G9',
    'RR',
    'DET',
    'L',
    'LAM',
    'TT',
    'DIV',
    'SpecRad',
    'Density',
    'Energy',
    'ApLen',
    'SmallW',
    'DegMax',
    'Diameter',
]
K = E[E.event_id.isin(keys) & E.unit.isin(units)]
OUT['key_events'] = {
    f'{r.event_id}|{r.unit}': [round(r.pre, 2), round(r.react, 2), bool(r.out_pre), bool(r.out_react)]
    for r in K.itertuples()
}
# 5. еталони (2.39): лінійний тренд і випадкове блукання (1 000 симуляцій, N = 250, seed 20261014)
rng = np.random.default_rng(20261014)
RW = np.cumsum(rng.standard_normal((1000, 250)), 1)
v = np.array([ind.rqa(w)[[0, 1, 3]] for w in RW])
OUT['rw_RR_DET_L'] = np.median(v, 0).round(3).tolist()
OUT['trend250_RR_DET_L'] = ind.rqa(np.arange(250, dtype=float))[[0, 1, 3]].round(3).tolist()
json.dump(OUT, open(V / 'ch23_numbers.json', 'w'), ensure_ascii=False, indent=1)
for k, v in OUT.items():
    if k != 'key_events':
        print(k, json.dumps(v, ensure_ascii=False)[:1500])
print(K.pivot_table(index='event_id', columns='unit', values='pre').round(1)[units].to_string())
print(K.pivot_table(index='event_id', columns='unit', values='react').round(1)[units].to_string())
