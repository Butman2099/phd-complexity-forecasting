"""Профілі індикаторів навколо подій і групи схожості — описовий аналіз поза протоколом (підрозділи 2.2–2.3,
формула (2.35), табл. 2.7, 2.11, рис. 2.6–2.10, 2.13, 2.16–2.19).

1. Групи схожості окремо для 37 ентропійних і мультифрактальних (G1–G6) та 41 рекурентної і мережевої міри (G7–G9):
   ієрархічна кластеризація (середній зв'язок, відстань 1 − |ρ|, ρ — Спірмен між Δ̃ на спокійних точках відліку трьох
   ринків, validation/ch22_corr_pooled.csv), поріг 0,6. У групі з двома і більше членами представник — член з
   найбільшою середньою |ρ|; члени з ρ < 0 з представником беруться зі знаком «−», щоб усі лінії групи рухалися в один
   бік.
2. Профіль індикатора навколо точки відліку τ (k = −K…K днів):
       D_i(τ + k) = s_i · [I_i(τ + k) − Ī_i[τ − H; τ − H + h − 1]] / σ_i,
   де Ī — середнє першого сегмента передкризового вікна (база статистики Δ_H, формула (2.29)), σ_i = 1,4826·MAD(Δ_H) на
   спокійних точках ринку, s_i = ±1 — знак вирівнювання. Середнє D_i за [τ − h; τ − 1] дорівнює Δ_H/σ_i (з точністю до
   медіани спокійних Δ_H).
3. Профіль групи — медіана профілів членів; профіль класу подій — медіана профілів груп за подіями; смуга спокійних
   періодів — 5-й і 95-й процентилі профілю групи за спокійними точками, після яких протягом K днів не починається
   кваліфіковане ядро.
4. Для кожної події і групи — середнє D за [τ − h; τ − 1] («до») і [τ; τ + h − 1] («після») та їхня різниця
   («реакція»); вихід за межі 5–95 % тих самих величин для спокійних точок.
5. Для рисунків — профілі, нормовані min–max у вікні [τ − K; τ + K] (формула (2.35)); обернені члени групи — 1 − Î.
Вихід: validation/ch22_simgroups.csv, ch22_profiles.npz, ch22_profiles_events.csv, ch22_profiles_calm.csv,
ch22_profiles_summary.csv.
Запуск: python scripts/67_event_profiles.py
"""

import importlib.util, json, numpy as np, pandas as pd
from pathlib import Path
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

R = Path(__file__).resolve().parents[1]


def load(name, file):
    """Імпорт скрипта з теки scripts як модуля (назви файлів починаються з цифр)."""
    spec = importlib.util.spec_from_file_location(name, R / 'scripts' / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ind = load('ind', '30_indicators.py')
vl = load('vl', '20_validation_lib.py')
vr = load('vr', '40_validation_run.py')
V = R / 'validation'
H = 60
h = H // 3
K = 125
CUT = 0.6
NAMES = ind.ALL_NAMES
PAR = {
    **{n: 'ENT' for n in ind.ENT_NAMES},
    **{n: 'MF' for n in ind.MF_NAMES},
    **{n: 'RQA' for n in ind.RQA_NAMES},
    **{n: 'NVG' for n in ind.NVG_NAMES},
}

# ---------------------------------------------------------------- 1. групи схожості
# кластеризація окремо для двох пар парадигм: ентропії й MF (підрозділ 2.2), RQA і граф видимості (підрозділ 2.3)
# тим самим методом; розбиття збігається з кластеризацією всіх 78 (змішана група «регулярність і детермінізм»
# розпадається
# на 11 ентропій і 11 мір RQA). Нумерація наскрізна: G1–G6 — 2.2, G7–G9 — 2.3; X1, X2 — окремі показники двох частин.
C = pd.read_csv(V / 'ch22_corr_pooled.csv', index_col=0).loc[NAMES, NAMES]
FAM = {'2.2': ind.ENT_NAMES + ind.MF_NAMES, '2.3': ind.RQA_NAMES + ind.NVG_NAMES}


def gname(members):
    """Позначення і назва групи схожості за її складом."""
    s = set(members)
    if {'ApEn', 'SampEn'} <= s:
        return 'G1', 'ентропії регулярності'
    if {'PermEn', 'AttnEn'} <= s:
        return 'G2', 'порядкові ентропії'
    if {'DivEn', 'CoSiEn'} <= s:
        return 'G3', 'ентропії різноманітності'
    if {'dAlpha', 'Carea'} <= s:
        return 'G4', 'ширина мультифрактального спектра'
    if {'Alpha0', 'D2'} <= s:
        return 'G5', 'положення спектра і кореляційна розмірність'
    if {'Asym', 'dS'} <= s:
        return 'G6', 'асиметрія спектра'
    if {'DET', 'L'} <= s:
        return 'G7', 'детермінізм і довжини ліній рекурентної діаграми'
    if {'RR', 'DETRR'} <= s:
        return 'G8', 'щільність рекурентностей'
    if {'HarmC', 'Density'} <= s:
        return 'G9', 'структура графа видимості'
    raise ValueError(members)


rows = []
for fam, names in FAM.items():
    Cf = C.loc[names, names]
    Dm = 1 - np.abs(Cf.values)
    np.fill_diagonal(Dm, 0)
    Dm = (Dm + Dm.T) / 2
    lab = pd.Series(fcluster(linkage(squareform(Dm, checks=False), 'average'), CUT, 'distance'), index=names)
    for k, idx in lab.groupby(lab).groups.items():
        idx = list(idx)
        if len(idx) == 1:
            gk, gn = ('X1' if fam == '2.2' else 'X2'), 'окремі показники'
            rows.append(
                dict(part=fam, group=gk, group_name=gn, indicator=idx[0], size=1, rep=False, sign=1, rho_rep=1.0)
            )
            continue
        sub = Cf.loc[idx, idx].abs().values
        np.fill_diagonal(sub, np.nan)
        rep = idx[int(np.nanargmax(np.nanmean(sub, 1)))]
        gk, gn = gname(idx)
        for i in idx:
            r = Cf.loc[i, rep]
            rows.append(
                dict(
                    part=fam,
                    group=gk,
                    group_name=gn,
                    indicator=i,
                    size=len(idx),
                    rep=(i == rep),
                    sign=1 if r >= 0 else -1,
                    rho_rep=round(float(r), 3),
                )
            )
G = pd.DataFrame(rows)
G['paradigm'] = G.indicator.map(PAR)
# орієнтація груп: «+» — напрям загальновживаного показника групи
ORIENT = {
    'G1': 'ApEn',
    'G2': 'PermEn',
    'G3': 'DivEn',
    'G4': 'dAlpha',
    'G5': 'D2',
    'G6': 'Asym',
    'G7': 'DET',
    'G8': 'RR',
    'G9': 'GlobEff',
}
for gk, ref in ORIENT.items():
    if int(G.loc[G.indicator == ref, 'sign'].iloc[0]) < 0:
        G.loc[G.group == gk, 'sign'] *= -1
GORDER = ['G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'X1', 'G7', 'G8', 'G9', 'X2']
order = {n: i for i, n in enumerate(NAMES)}
G['_g'] = G.group.map(GORDER.index)
G['_i'] = G.indicator.map(order)
G = G.sort_values(['_g', 'rep', 'sign', '_i'], ascending=[True, False, False, True]).drop(columns=['_g', '_i'])
G = G[['part', 'group', 'group_name', 'indicator', 'paradigm', 'size', 'rep', 'sign', 'rho_rep']]
G.to_csv(V / 'ch22_simgroups.csv', index=False)
GROUPS = [
    (
        k,
        G[G.group == k].group_name.iloc[0],
        G[G.group == k].indicator.tolist(),
        dict(zip(G[G.group == k].indicator, G[G.group == k].sign)),
    )
    for k in GORDER
]
print('груп:', len(GROUPS), [(k, len(m)) for k, _, m, _ in GROUPS])
print(G[G.rep][['group', 'indicator']].to_string(index=False))

# ---------------------------------------------------------------- 2–3. профілі
ks = np.arange(-K, K + 1)
out = {'ks': ks}
ev_rows, calm_rows = [], []
for a in vl.ASSETS:
    I, n = vr.series(a)
    calm = np.flatnonzero(vl.calm_mask(a, H, vr.A_, vr.M_, n))
    # суворіший набір для смуги: жодне кваліфіковане ядро не починається в [τ; τ + K]
    starts = vr.A_[vr.A_.asset == a].i0.values
    strict = np.array([t for t in calm if t - K >= 0 and t + K < n and not np.any((starts >= t) & (starts <= t + K))])
    E = vr.M_[(vr.M_.asset == a) & vr.M_.eligible].sort_values('i0')
    sig = {}
    for c in NAMES:
        d = vl.delta_series(I[c], H)
        ref = d[calm]
        ref = ref[~np.isnan(ref)]
        sig[c] = 1.4826 * np.median(np.abs(ref - np.median(ref)))

    def prof(c, taus, sign=1):
        x = np.asarray(I[c], float)
        m = pd.Series(x).rolling(h, min_periods=int(0.8 * h)).mean().values
        P = np.full((len(taus), len(ks)), np.nan)
        for j, t in enumerate(taus):
            lo, hi = t - K, t + K + 1
            seg = np.full(len(ks), np.nan)
            a0, b0 = max(lo, 0), min(hi, n)
            seg[a0 - lo : b0 - lo] = x[a0:b0]
            base = m[t - H + h - 1] if t - H + h - 1 >= 0 else np.nan
            P[j] = sign * (seg - base) / sig[c]
        return P

    taus = E.i0.values.astype(int)
    out[f'{a}_events'] = E.event_id.values.astype(str)
    out[f'{a}_cls'] = E.cls.values.astype(str)
    out[f'{a}_origin'] = E.origin.values.astype(str)
    out[f'{a}_bubble'] = E.B.values.astype(bool)
    for c in NAMES:
        sgn = int(G.set_index('indicator').sign.get(c, 1))
        out[f'{a}|{c}'] = prof(c, taus, sgn).astype(np.float32)
    PRE = (ks >= -h) & (ks <= -1)
    POST = (ks >= 0) & (ks <= h - 1)
    units = []  # (назва, профілі подій, профілі спокійних якорів)
    for gk, gn, mem, sg in GROUPS:
        if gk.startswith('X'):
            for c in mem:
                units.append((c, out[f'{a}|{c}'], prof(c, strict, sg[c])))
            continue
        Pe = np.nanmedian(np.stack([out[f'{a}|{c}'] for c in mem]), 0)  # події × k
        Pc = np.nanmedian(np.stack([prof(c, strict, sg[c]) for c in mem]), 0)  # спокійні × k
        out[f'{a}|{gk}|ev'] = Pe.astype(np.float32)
        out[f'{a}|{gk}|calm_q'] = np.nanpercentile(Pc, [5, 25, 50, 75, 95], 0).astype(np.float32)
        units.append((gk, Pe, Pc))
    for u, Pe, Pc in units:
        pre, post = np.nanmean(Pe[:, PRE], 1), np.nanmean(Pe[:, POST], 1)
        cpre, cpost = np.nanmean(Pc[:, PRE], 1), np.nanmean(Pc[:, POST], 1)
        lo1, hi1 = np.nanpercentile(cpre, [5, 95])
        lo2, hi2 = np.nanpercentile(cpost, [5, 95])
        lo3, hi3 = np.nanpercentile(cpost - cpre, [5, 95])
        calm_rows.append(
            dict(
                asset=a,
                unit=u,
                q5_pre=lo1,
                q95_pre=hi1,
                q5_post=lo2,
                q95_post=hi2,
                q5_react=lo3,
                q95_react=hi3,
                n_calm=len(strict),
            )
        )
        for j, e in enumerate(E.event_id.values):
            ev_rows.append(
                dict(
                    asset=a,
                    event_id=e,
                    cls=E.cls.values[j],
                    origin=E.origin.values[j],
                    bubble=bool(E.B.values[j]),
                    unit=u,
                    pre=pre[j],
                    post=post[j],
                    react=post[j] - pre[j],
                    out_pre=bool(pre[j] < lo1 or pre[j] > hi1),
                    out_post=bool(post[j] < lo2 or post[j] > hi2),
                    out_react=bool(post[j] - pre[j] < lo3 or post[j] - pre[j] > hi3),
                )
            )

    # ---- нормовані профілі для рисунків (min–max у вікні [τ − K; τ + K], як у попередніх працях автора)
    def seg_of(x, taus):
        Sg = np.full((len(taus), len(ks)), np.nan)
        for j, t in enumerate(taus):
            lo, hi = t - K, t + K + 1
            a0, b0 = max(lo, 0), min(hi, n)
            Sg[j, a0 - lo : b0 - lo] = x[a0:b0]
        return Sg

    def mm(Sg):
        lo = np.nanmin(Sg, 1, keepdims=True)
        hi = np.nanmax(Sg, 1, keepdims=True)
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(hi > lo, (Sg - lo) / (hi - lo), np.nan)

    price = pd.read_csv(R / 'data' / f'series_{a}.csv').close.values.astype(float)
    out[f'{a}|price|N'] = mm(seg_of(price, taus)).astype(np.float32)
    out[f'{a}|price|N_calm_q'] = np.nanpercentile(mm(seg_of(price, strict)), [5, 25, 50, 75, 95], 0).astype(np.float32)
    for gk, gn, mem, sg in GROUPS:
        Ne, Nc = [], []
        for c in mem:
            x = np.asarray(I[c], float)
            ne, nc = mm(seg_of(x, taus)), mm(seg_of(x, strict))
            if sg[c] < 0:
                ne, nc = 1 - ne, 1 - nc
            out[f'{a}|{c}|N'] = ne.astype(np.float32)
            Ne.append(ne)
            Nc.append(nc)
        if gk.startswith('X'):
            continue
        out[f'{a}|{gk}|N'] = np.nanmedian(np.stack(Ne), 0).astype(np.float32)
        out[f'{a}|{gk}|N_calm_q'] = np.nanpercentile(np.nanmedian(np.stack(Nc), 0), [5, 25, 50, 75, 95], 0).astype(
            np.float32
        )
    out[f'{a}_n_strict'] = len(strict)
    print(a, 'подій', len(taus), 'спокійних якорів', len(calm), 'суворих', len(strict))
np.savez_compressed(V / 'ch22_profiles.npz', **out)
EVR = pd.DataFrame(ev_rows)
EVR.to_csv(V / 'ch22_profiles_events.csv', index=False)
pd.DataFrame(calm_rows).to_csv(V / 'ch22_profiles_calm.csv', index=False)
S = (
    EVR.groupby(['asset', 'unit', 'cls'])
    .agg(
        n=('pre', 'size'),
        med_pre=('pre', 'median'),
        med_post=('post', 'median'),
        med_react=('react', 'median'),
        share_pre_out=('out_pre', 'mean'),
        share_post_out=('out_post', 'mean'),
        share_react_out=('out_react', 'mean'),
    )
    .reset_index()
)
S.to_csv(V / 'ch22_profiles_summary.csv', index=False)
print(EVR[EVR.unit.str.match(r'G[1-9]$')].groupby('asset')[['out_pre', 'out_post', 'out_react']].mean().round(3))
