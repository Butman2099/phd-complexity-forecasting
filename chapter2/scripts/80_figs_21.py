"""Рисунки 2.1–2.5 підрозділу 2.1.

  2.1 (а–г) — правило виділення і класифікації кризових подій (схема, приклад BTC-USD листопада 2018 р., площина
              «тривалість ядра — нормована інтенсивність» усіх кваліфікованих просідань);
  2.2 (а, б) — мультифрактальні характеристики біноміального каскаду і вікна S&P 500 перед падінням жовтня 2008 р.;
  2.3 (а, б) — побудова природного графа видимості на 45 днях S&P 500 перед падінням лютого 2020 р.;
  2.4 (а–в) — ковзне вікно і перетворення ряду для чотирьох парадигм;
  2.5 (а, б) — методика перевірки індикаторів-передвісників (схема; вікна, статистика Δ_H і час випередження).
Кожна частина — окремий файл fig/fig2_N{a,b,...}.png. Стиль — common/figstyle.py.
Вхід: data/series_*.csv, events/catalog_*.csv, events/calib_choice.json, indicators/SPX_indicators.parquet.
Запуск: python scripts/80_figs_21.py [2_1,2_2,...]   (без аргументу — усі рисунки)
"""

import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / 'scripts'), str(R.parent / 'common')]
import figstyle as D
from figstyle import box, arrow, line, text, INK
import matplotlib, matplotlib.dates as mdates

D.setup()
ONLY = sys.argv[1].split(',') if len(sys.argv) > 1 else None


def want(k):
    return ONLY is None or k in ONLY


F = R / 'fig'
COL = D.ASSET_COL
NAME = {'SPX': 'S&P 500', 'BTC': 'BTC-USD', 'BRENT': 'Brent'}
C_ACC = D.C_RED
fz = lambda v, d=2: f'{v:.{d}f}'.replace('.', ',')

# ================================================================== рис. 2.1
if want('2_1'):
    C = json.load(open(R / 'events' / 'calib_choice.json'))
    A = pd.read_csv(R / 'events' / 'catalog_all.csv', parse_dates=['peak', 'trough', 't0', 't1'])
    M = pd.read_csv(R / 'events' / 'catalog_main_final.csv', parse_dates=['peak', 'trough', 't0', 't1'])
    # (а) схема
    W, H = D.FULL, 7.35
    f, ax = D.scheme(W, H)
    g = 0.42
    ws = [3.35, 3.55, 2.75]
    wc = W - 0.1 - sum(ws) - 3 * g
    xs = [0.05]
    [xs.append(xs[-1] + w + g) for w in ws]
    y1, h1 = 0.05, 2.65
    FS_ = 10.5
    box(ax, xs[0], y1, ws[0], h1, f'ε-просідання:\nвідскок < ε = {fz(C["eps0"], 1)}σ$_d$\n(пік → дно)', fs=FS_)
    box(ax, xs[1], y1, ws[1], h1, f'ядро [$t_0$; $t_1$]: max z,\nz = D / (σ$_d$√T),\nT ≥ {C["tmin"]} дн.', fs=FS_)
    box(ax, xs[2], y1, ws[2], h1, f'z ≥ $z_k$ = {fz(C["zk"])}:\nкваліфікована\nподія', fs=FS_)
    hA, hB = 1.5, 1.0
    box(
        ax,
        xs[3],
        y1,
        wc,
        hA,
        f'КРАХ: z ≥ $z_c$ = {fz(C["zc"], 1)},\nT ≤ $T_c$ = {C["Tc"]} дн., є день\nз r/σ$_d$ ≤ −3',
        fc='0.9',
        fs=FS_,
    )
    box(ax, xs[3], y1 + h1 - hB, wc, hB, 'КРИТИЧНА ПОДІЯ:\nусі інші кваліфіковані', fc='0.97', fs=FS_)
    ym = y1 + h1 / 2
    arrow(ax, xs[0] + ws[0], ym, xs[1], ym)
    arrow(ax, xs[1] + ws[1], ym, xs[2], ym)
    arrow(ax, xs[2] + ws[2], ym - 0.3, xs[3], y1 + hA / 2)
    arrow(ax, xs[2] + ws[2], ym + 0.3, xs[3], y1 + h1 - hB / 2)
    y2, h2 = y1 + h1 + 0.55, 2.05
    w2 = (W - 0.1 - 2 * g) / 3
    x2 = [0.05 + i * (w2 + g) for i in range(3)]
    box(
        ax,
        x2[0],
        y2,
        w2,
        h2,
        'декластеризація: між\nголовними подіями ≥ L = W\nднів (250 / 100); решта —\nсупутні події',
        fs=FS_,
    )
    box(
        ax,
        x2[1],
        y2,
        w2,
        h2,
        'бульбашка B: BSADF,\np < 0,05, вибухове зростання\nза 60 днів до найвищої\nціни перед $t_0$',
        fs=FS_,
    )
    box(
        ax,
        x2[2],
        y2,
        w2,
        h2,
        'тригер X: датований\nзовнішній шок у [$t_0$ − 5 дн.;\n$t_1$], прямо пов\'язаний\nіз падінням',
        fs=FS_,
    )
    arrow(ax, xs[2] + ws[2] / 2, y1 + h1, x2[0] + w2 / 2, y2)
    y3 = y2 + h2 + 0.5
    box(
        ax,
        0.05,
        y3,
        W - 0.1,
        H - y3 - 0.05,
        'походження: ендогенна (B, не X) · екзогенна (X, не B) · змішана (B і X) · невизначена (ні B, ні X)',
        fc='0.95',
        fs=FS_,
    )
    for xx in x2:
        arrow(ax, xx + w2 / 2, y2 + h2, xx + w2 / 2, y3)
    D.save(f, F / 'fig2_1a.png')
    # (б) приклад BTC-16 і (в) нормовані доходності
    e = M[M.event_id == 'BTC-16'].iloc[0]
    s = pd.read_csv(R / 'data' / 'series_BTC.csv', parse_dates=['date']).set_index('date').close
    x = np.log(s)
    r = x.diff()
    a0, a1 = e.peak - pd.Timedelta(130, unit='D'), e.trough + pd.Timedelta(25, unit='D')
    seg = s.loc[a0:a1]
    w0 = s.index[int(e.i0) - 100]
    loc = mdates.MonthLocator(bymonth=[5, 8, 11])
    fmt = mdates.DateFormatter('%m.%y')
    f, ax1 = D.subplots(1, 1, D.HALF, 6.4)
    ax1.semilogy(seg.index, seg.values, color=COL['BTC'], lw=1.0)
    ax1.axvspan(w0, e.t0, color='0.9', lw=0, zorder=0)
    ax1.axvspan(e.t0, e.t1, color='0.6', lw=0, zorder=0)
    ax1.plot([e.peak, e.trough], [s[e.peak], s[e.trough]], 'o', ms=4, mfc='white', mec='k', mew=0.8)
    ax1.text(e.peak, s[e.peak] * 1.07, 'пік', ha='center', fontsize=D.FS_SMALL)
    ax1.text(e.trough + pd.Timedelta(4, unit='D'), s[e.trough] * 0.97, 'дно', ha='left', va='top', fontsize=D.FS_SMALL)
    ax1.text(
        w0 + pd.Timedelta(3, unit='D'),
        seg.max() * 1.22,
        'вікно σ$_d$ (W = 100)',
        ha='left',
        va='top',
        fontsize=D.FS_SMALL,
    )
    ax1.text(
        e.t0 - pd.Timedelta(4, unit='D'),
        seg.min() * 0.8,
        f'ядро: T = {int(e["T"])} дн.,\n−{fz(e.drop_pct, 1)} %, z = {fz(e.z)}',
        fontsize=D.FS_SMALL,
        va='bottom',
        ha='right',
    )
    ax1.set_ylim(seg.min() * 0.6, seg.max() * 1.3)
    ax1.set_yticks([3000, 4000, 6000, 8000])
    ax1.set_xlim(a0, a1)
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{v:,.0f}'.replace(',', ' ')))
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_ylabel('дол. США (лог. шкала)')
    ax1.xaxis.set_major_locator(loc)
    ax1.xaxis.set_major_formatter(fmt)
    ax1.xaxis.set_minor_locator(mdates.MonthLocator())
    D.save(f, F / 'fig2_1b.png')
    f, ax2 = D.subplots(1, 1, D.HALF, 6.4)
    sig = r.rolling(100).std()
    zr_core = r.loc[a0:a1] / sig[e.t0]
    ax2.bar(
        zr_core.index,
        zr_core.values,
        width=0.8,
        color=np.where((zr_core.index > e.t0) & (zr_core.index <= e.t1), 'k', '0.6'),
        lw=0,
    )
    ax2.axhline(-3, color='k', ls='--', lw=0.7)
    ax2.text(seg.index[3], -3.25, '−3σ$_d$', va='top', fontsize=D.FS_SMALL)
    ax2.axhline(0, color='0.3', lw=0.4)
    ax2.set_ylabel('r / σ$_d$')
    ax2.set_xlim(a0, a1)
    ax2.xaxis.set_major_locator(loc)
    ax2.xaxis.set_major_formatter(fmt)
    ax2.xaxis.set_minor_locator(mdates.MonthLocator())
    D.save(f, F / 'fig2_1c.png')
    # (г) площина T–z
    f, ax3 = D.subplots(1, 1, D.FULL, 7.0)
    for n, mk in [('SPX', 'o'), ('BTC', 's'), ('BRENT', '^')]:
        d = A[A.asset == n]
        for cl, filled in [('crash', True), ('critical', False)]:
            dd = d[d.cls == cl]
            ax3.scatter(
                dd['T'],
                dd.z,
                s=16 if filled else 14,
                marker=mk,
                facecolors=COL[n] if filled else 'none',
                edgecolors=COL[n],
                linewidths=0.7,
                label=f'{NAME[n]}: {"крахи" if filled else "критичні"}',
            )
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.axhline(C['zk'], color='0.3', ls=':', lw=0.8)
    ax3.axhline(C['zc'], color='0.3', ls='--', lw=0.8)
    ax3.axvline(C['Tc'], color='0.3', ls='-.', lw=0.8)
    ax3.text(1.05, C['zk'] * 1.04, f'$z_k$ = {fz(C["zk"])}', fontsize=D.FS_SMALL)
    ax3.text(1.05, C['zc'] * 1.04, f'$z_c$ = {fz(C["zc"], 1)}', fontsize=D.FS_SMALL)
    ax3.text(C['Tc'] * 0.93, 22, f'$T_c$ = {C["Tc"]}', fontsize=D.FS_SMALL, ha='right')
    ax3.set_xlabel('тривалість ядра T, днів')
    ax3.set_ylabel('нормована інтенсивність z')
    ax3.set_xticks([1, 2, 3, 5, 10, 20, 45, 100])
    ax3.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax3.set_yticks([3, 5, 10, 20])
    ax3.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax3.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax3.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax3.set_ylim(C['zk'] * 0.95, 30)
    f.legend(loc='outside right center', handletextpad=0.2, labelspacing=0.5)
    D.save(f, F / 'fig2_1d.png')

# ================================================================== рис. 2.2–2.4
if want('2_2') or want('2_3') or want('2_4'):
    spec = importlib.util.spec_from_file_location('ind', R / 'scripts' / '30_indicators.py')
    ind = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ind)
    spx = pd.read_csv(R / 'data' / 'series_SPX.csv', parse_dates=['date'])
    Q = ind.Q
    C_SPX, C_GREY = COL['SPX'], '0.5'

if want('2_2'):

    def spectrum(h):
        tau = Q * h - 1
        a = np.gradient(tau, Q, edge_order=2)
        return tau, a, Q * a - tau

    rng = np.random.default_rng(7)
    aa = 0.75
    k = 13
    m = np.array([1.0])
    for _ in range(k):
        w = np.where(rng.random(len(m)) < 0.5, aa, 1 - aa)
        m = np.column_stack([m * w, m * (1 - w)]).ravel()
    xx = (m - m.mean()) / m.std()
    sc = np.unique(np.round(np.logspace(1, np.log10(len(xx) // 4), 20)).astype(int))
    Fl = ind.fluct(xx, sc)
    h_cas = np.array([np.polyfit(np.log(sc), np.log(Fl[i]), 1)[0] for i in range(len(Q))])
    qq = np.linspace(-5, 5, 401)
    qq = qq[np.abs(qq) > 1e-9]
    h_an = 1 / qq - np.log(aa**qq + (1 - aa) ** qq) / (qq * np.log(2))
    i0 = int(spx.index[spx.date == '2008-10-01'][0])
    vals, h_spx = ind.mfdfa(spx.close.values[i0 - 250 : i0])
    tau, al, fa = spectrum(h_spx)
    f, a1 = D.subplots(1, 1, 6.9, 7.0)
    a1.plot(qq, h_an, color=C_GREY, lw=1.1, label='каскад, аналітично')
    a1.plot(Q, h_cas, 'o', ms=4, mfc='white', mec=C_GREY, mew=0.9, label='каскад, MF-DFA')
    a1.plot(Q, h_spx, 's-', ms=4, color=C_SPX, label='S&P 500, 250 дн.')
    a1.axhline(0.5, color='0.3', lw=0.5, ls=':')
    a1.text(4.9, 0.52, 'h = 0,5', fontsize=D.FS_SMALL, ha='right', va='bottom', color='0.3')
    a1.set_xlabel('q')
    a1.set_ylabel('h(q)')
    a1.legend(loc='upper right', fontsize=D.FS_SMALL, handlelength=1.4)
    a1.set_ylim(None, max(h_an.max(), h_spx.max()) + 0.35)
    D.save(f, F / 'fig2_2a.png')
    tauc, alc, fc = spectrum(h_cas)
    f, a2 = D.subplots(1, 1, 9.3, 7.0)
    a2.plot(alc, fc, 'o-', ms=3.3, color=C_GREY, mfc='white', lw=0.8, label='каскад')
    a2.plot(al, fa, 's-', ms=3.8, color=C_SPX, label='S&P 500')
    amin, amax = al.min(), al.max()
    j0 = np.argmax(fa)
    a0 = al[j0]
    f_min_a, f_max_a = fa[np.argmin(al)], fa[np.argmax(al)]
    yb = min(fa.min(), fc.min()) - 0.36
    for x_ in (amin, a0, amax):
        a2.plot([x_, x_], [yb + 0.02, fa[np.argmin(np.abs(al - x_))]], color='0.35', lw=0.5, ls=':')

    def dim(x1, x2, y, t):
        a2.annotate(
            '', xy=(x1, y), xytext=(x2, y), arrowprops=dict(arrowstyle='<->', lw=0.7, color='0.2', shrinkA=0, shrinkB=0)
        )
        a2.text((x1 + x2) / 2, y - 0.03, t, ha='center', va='top', fontsize=D.FS_SMALL)

    dim(amin, a0, yb + 0.3, r'$\Delta\alpha_L$')
    dim(a0, amax, yb + 0.3, r'$\Delta\alpha_R$')
    dim(amin, amax, yb + 0.02, r'$\Delta\alpha$')
    a2.text(amin, f_min_a + 0.04, r'$\alpha_{\min}$', fontsize=D.FS_SMALL, ha='right', va='bottom')
    a2.text(a0, fa[j0] + 0.03, r'$\alpha_0$', fontsize=D.FS_SMALL, ha='center', va='bottom')
    a2.text(amax, f_max_a + 0.04, r'$\alpha_{\max}$', fontsize=D.FS_SMALL, ha='left', va='bottom')
    xr = amax + 0.07
    a2.annotate(
        '',
        xy=(xr, f_min_a),
        xytext=(xr, f_max_a),
        arrowprops=dict(arrowstyle='<->', lw=0.7, color=C_ACC, shrinkA=0, shrinkB=0),
    )
    a2.plot([amin, xr], [f_min_a] * 2, color=C_ACC, lw=0.4, ls=':')
    a2.plot([amax, xr], [f_max_a] * 2, color=C_ACC, lw=0.4, ls=':')
    a2.text(xr + 0.02, (f_min_a + f_max_a) / 2, r'$\Delta f$', color=C_ACC, fontsize=D.FS_SMALL, va='center')
    a2.set_ylim(yb - 0.25, 1.15)
    a2.set_xlabel('α')
    a2.set_ylabel('f(α)')
    a2.legend(loc='lower right', fontsize=D.FS_SMALL, handlelength=1.4)
    D.save(f, F / 'fig2_2b.png')
    print('fig2_2: dAlpha =', round(vals[0], 3))

if want('2_3'):
    from ts2vg import NaturalVG

    it0 = int(spx.index[spx.date == '2020-02-21'][0])
    n = 45
    d = spx.iloc[it0 - n : it0]
    y = d.close.to_numpy(copy=True)
    t = np.arange(n)
    E = np.array(NaturalVG().build(y).edges)[:, :2].astype(int)
    deg = np.bincount(E.ravel(), minlength=n)
    hub = np.argsort(deg)[-3:]
    tick = np.arange(0, n, 5)
    f, b1 = D.subplots(1, 1, D.FULL, 6.6)
    base = y.min() - 0.25 * (y.max() - y.min())
    for a, b in E:
        b1.plot([a, b], [y[a], y[b]], color='0.65', lw=0.4, zorder=1)
    b1.vlines(t, base, y, color=C_SPX, lw=2.2, alpha=0.85, zorder=2)
    b1.scatter(t[hub], y[hub], s=30, facecolor=C_ACC, edgecolor='white', lw=0.5, zorder=3)
    for i in hub:
        b1.text(
            i,
            y[i] + 0.015 * (y.max() - base),
            f'k = {deg[i]}',
            fontsize=D.FS_SMALL,
            ha='center',
            va='bottom',
            color=C_ACC,
        )
    b1.set_ylim(base, y.max() + 0.14 * (y.max() - base))
    b1.set_xlim(-1, n)
    b1.set_ylabel('S&P 500, пункти')
    b1.set_xticks(tick)
    b1.set_xticklabels([d.date.iloc[i].strftime('%d.%m') for i in tick])
    D.no_minor(b1, y=False)
    D.save(f, F / 'fig2_3a.png')
    f, b2 = D.subplots(1, 1, D.FULL, 4.2)
    b2.bar(t, deg, color=np.where(np.isin(t, hub), C_ACC, '0.55'), width=0.75)
    b2.set_ylabel('ступінь k')
    b2.set_xlim(-1, n)
    b2.set_xticks(tick)
    b2.set_xticklabels([d.date.iloc[i].strftime('%d.%m') for i in tick])
    D.no_minor(b2, y=False)
    b2.set_xlabel(f'торгові дні {d.date.iloc[0]:%d.%m.%Y}–{d.date.iloc[-1]:%d.%m.%Y}')
    D.save(f, F / 'fig2_3b.png')
    print('fig2_3: edges', len(E), 'max deg', deg.max())

if want('2_4'):
    ind_df = pd.read_parquet(R / 'indicators' / 'SPX_indicators.parquet')
    W = 250
    it = int(spx.index[spx.date == '2008-09-12'][0])
    lo, hi = it - 420, it + 160
    dts = spx.date.iloc[lo:hi]
    px = spx.close.iloc[lo:hi]
    f, c1 = D.subplots(1, 1, D.FULL, 5.6)
    c1.plot(dts, px, color=C_SPX)
    c1.axvspan(spx.date.iloc[it - W + 1], spx.date.iloc[it], color='0.86', zorder=0, lw=0)
    c1.axvline(spx.date.iloc[it], color=C_ACC, lw=0.9)
    ymx = spx.close.iloc[it - W + 1 : it + 1].max()
    c1.annotate(
        '',
        xy=(spx.date.iloc[it + 45], px.max() * 0.93),
        xytext=(spx.date.iloc[it + 3], px.max() * 0.93),
        arrowprops=dict(arrowstyle='->', lw=0.9, color='0.25'),
    )
    c1.text(
        spx.date.iloc[it - W // 2],
        px.min() * 1.01,
        f'вікно W = {W} днів: [t − W + 1; t]',
        ha='center',
        va='bottom',
        fontsize=D.FS_TICK,
    )
    c1.text(spx.date.iloc[it + 5], px.max() * 0.95, 'крок 1 день', fontsize=D.FS_SMALL, color='0.25', va='bottom')
    c1.text(spx.date.iloc[it], px.max() * 1.01, ' t', color=C_ACC, fontsize=D.FS_TICK, va='bottom')
    c1.set_ylim(px.min() * 0.97, px.max() * 1.07)
    c1.set_xlim(dts.iloc[0], dts.iloc[-1])
    c1.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    c1.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    c1.xaxis.set_minor_locator(mdates.MonthLocator())
    c1.set_ylabel('S&P 500, пункти')
    D.save(f, F / 'fig2_4a.png')
    pw = spx.close.values[it - W + 1 : it + 1]
    xs_ = (pw - pw.mean()) / pw.std(ddof=1)
    rr = np.diff(np.log(pw))
    rs = (rr - rr.mean()) / rr.std(ddof=1)
    f, axs = D.subplots(1, 3, D.FULL, 5.0)
    for ax, (ser, ttl, lab) in zip(
        axs,
        [
            (xs_, 'стандартизовані ціни', 'ентропії, RQA'),
            (rs, 'станд. лог-доходності', 'MF-DFA'),
            (pw, 'ціни без перетворення', 'граф видимості'),
        ],
    ):
        ax.plot(ser, color=C_SPX, lw=0.8)
        ax.set_title(ttl, fontsize=D.FS_TICK)
        ax.text(0.04, 0.04, '→ ' + lab, transform=ax.transAxes, fontsize=D.FS_SMALL, color=C_ACC)
        ax.set_xticks([0, len(ser) - 1])
        tl = ax.set_xticklabels(['t − W + 1', 't'])
        tl[0].set_ha('left')
        tl[1].set_ha('right')
        D.no_minor(ax, y=False)
        ax.set_xlim(-3, len(ser) + 2)
    lo_, hi_ = axs[2].get_ylim()
    axs[2].set_ylim(lo_ - 0.25 * (hi_ - lo_), hi_)
    for ax in axs[:2]:
        lo_, hi_ = ax.get_ylim()
        ax.set_ylim(lo_ - 0.25 * (hi_ - lo_), hi_)
    D.save(f, F / 'fig2_4b.png')
    f, c3 = D.subplots(1, 1, D.FULL, 4.8)
    sel = ind_df[(ind_df.t >= lo) & (ind_df.t < hi)]
    c3.plot(spx.date.values[sel.t.values], sel.SampEn.values, color=C_SPX)
    v = ind_df[ind_df.t == it].SampEn.values[0]
    c3.plot(spx.date.iloc[it], v, 'o', color=C_ACC, ms=5)
    c3.text(spx.date.iloc[it], v, '   $I_t$', color=C_ACC, va='center', fontsize=D.FS)
    c3.set_xlim(dts.iloc[0], dts.iloc[-1])
    c3.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    c3.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    c3.xaxis.set_minor_locator(mdates.MonthLocator())
    c3.set_ylabel('SampEn')
    D.save(f, F / 'fig2_4c.png')

# ================================================================== рис. 2.5
if want('2_5'):
    W, H = D.FULL, 8.6
    f, ax = D.scheme(W, H)
    g = 0.35
    w3 = (W - 0.1 - 2 * g) / 3
    x3 = [0.05 + i * (w3 + g) for i in range(3)]
    h1 = 2.3
    box(
        ax,
        x3[0],
        0.05,
        w3,
        h1,
        '78 індикаторів складності $I_t$\nчотирьох парадигм; вікно W,\nкрок 1, лише минулі дані',
        fs=10,
    )
    box(
        ax,
        x3[1],
        0.05,
        w3,
        h1,
        'каталог (табл. 2.2): 94 головні\nподії; точка відліку τ = $t_0$ —\nпочаток ядра; групи: усі, крахи,\nкритичні, ендо-, екзогенні',
        fs=10,
    )
    box(
        ax,
        x3[2],
        0.05,
        w3,
        h1,
        'спокійні точки відліку: ≥ L\nпісля головної події, без\nкваліфікованих ядер у [τ; τ + H]:\n3 856 / 1 211 / 2 581',
        fs=10,
    )
    y2 = h1 + 0.5
    h2 = 1.25
    box(
        ax,
        0.05,
        y2,
        W - 0.1,
        h2,
        'статистика передвісника $\\Delta_H(\\tau)$: середнє за [τ − h; τ − 1] мінус середнє за [τ − H; τ − H + h − 1],\nH = 60, h = 20; для об\'єднання ринків — робастна стандартизація за спокійними точками відліку',
        fc='0.95',
        fs=10,
    )
    for xx in x3:
        arrow(ax, xx + w3 / 2, 0.05 + h1, W / 2 + (xx + w3 / 2 - W / 2) * 0.55, y2)
    y3 = y2 + h2 + 0.45
    h3 = 1.35
    box(
        ax,
        0.05,
        y3,
        W - 0.1,
        h3,
        'перевірка передвісника: AUC змін Δ перед подіями проти спокійних точок відліку; p — тест циклічного\nзсуву (R = 9 999); поправки Бенджаміні–Хохберга і Холма; перевірка в «чистих» вікнах',
        fc='0.9',
        fs=10,
    )
    arrow(ax, W / 2, y2 + h2, W / 2, y3)
    y4 = y3 + h3 + 0.45
    h4 = H - y4 - 0.05
    box(
        ax,
        x3[0],
        y4,
        w3,
        h4,
        'гіпотези H1–H5: H1, H2 —\nендогенні та екзогенні; H3 —\nуніверсальні та специфічні;\nH4 — понад Δα; H5 — напрям',
        fs=10,
    )
    box(
        ax,
        x3[1],
        y4,
        w3,
        h4,
        'час випередження: сигнал\n$s\\tilde\\Delta\\geq\\theta$ 3 дні поспіль; θ і s —\nна ранніх подіях (Юден); HR,\nFAR, NSR, ℓ — на пізніших',
        fs=10,
    )
    box(
        ax,
        x3[2],
        y4,
        w3,
        h4,
        'дев\'ять перевірок чутливості:\nH = 40, 20; відлік у піку; інші\nкаталоги; чисті вікна; τ Кендалла;\nMF-DFA; BTC з 2014 р.; тригери',
        fs=10,
    )
    for xx in x3:
        arrow(ax, W / 2 + (xx + w3 / 2 - W / 2) * 0.55, y3 + h3, xx + w3 / 2, y4)
    D.save(f, F / 'fig2_5a.png')
    # (б) часова вісь
    rng = np.random.default_rng(5)
    n = 215
    t = np.arange(n)
    tau = 175
    Hh = 60
    h = 20
    I = np.cumsum(rng.standard_normal(n)) * 0.06
    I[tau - Hh : tau] -= np.linspace(0, 1.5, Hh) ** 1.3
    I[tau:] = I[tau - 1] - 0.9 + np.cumsum(rng.standard_normal(n - tau)) * 0.12
    lo, hi_ = I.min(), I[60:].max()
    rg = hi_ - lo
    f, a2 = D.subplots(1, 1, D.FULL, 6.6)
    top = hi_ + 0.5 * rg
    bot = lo - 0.6 * rg
    a2.set_ylim(bot, top)
    a2.plot(t, I, color=COL['SPX'], lw=1.0)
    a2.axvspan(tau - Hh, tau, color='0.93', lw=0, zorder=0)
    a2.axvspan(tau - Hh, tau - Hh + h, color='0.82', lw=0, zorder=0)
    a2.axvspan(tau - h, tau, color='0.82', lw=0, zorder=0)
    m1 = I[tau - Hh : tau - Hh + h].mean()
    m2 = I[tau - h : tau].mean()
    a2.hlines(m1, tau - Hh, tau - Hh + h, color='k', lw=1.4)
    a2.hlines(m2, tau - h, tau, color='k', lw=1.4)
    a2.hlines(m1, tau - Hh + h, tau + 6, color='k', lw=0.5, ls=':')
    a2.hlines(m2, tau, tau + 6, color='k', lw=0.5, ls=':')
    a2.annotate('', xy=(tau + 6, m2), xytext=(tau + 6, m1), arrowprops=dict(arrowstyle='<->', lw=0.8))
    a2.text(tau + 8, (m1 + m2) / 2, '$\\Delta_H(\\tau)$', ha='left', va='center', fontsize=D.FS)
    a2.axvline(tau, color='k', lw=0.8, ls='--')
    a2.text(
        tau - Hh / 2,
        top - 0.05 * rg,
        'передкризове вікно\n[τ − H; τ − 1]',
        fontsize=D.FS_SMALL,
        ha='center',
        va='top',
        linespacing=1.0,
    )
    a2.text(tau + 1.5, top - 0.05 * rg, 'τ = $t_0$', fontsize=D.FS_SMALL, va='top')
    a2.text(
        tau - Hh + h / 2,
        bot + 0.05 * rg,
        'перші\nh днів',
        fontsize=D.FS_SMALL,
        ha='center',
        va='bottom',
        linespacing=1.0,
    )
    a2.text(
        tau - h / 2, bot + 0.05 * rg, 'останні\nh днів', fontsize=D.FS_SMALL, ha='center', va='bottom', linespacing=1.0
    )
    ta = tau - 27
    a2.plot([ta], [I[ta]], 'v', ms=6, mfc='white', mec='k', mew=0.8, zorder=5)
    a2.annotate(
        'перший сигнал\n($s\\tilde\\Delta\\geq\\theta$ 3 дні поспіль)',
        xy=(ta, I[ta]),
        xytext=(ta - 45, I[ta] + 0.35 * rg),
        fontsize=D.FS_SMALL,
        ha='center',
        arrowprops=dict(arrowstyle='-', lw=0.5, color='0.3'),
    )
    ya = bot + 0.42 * rg
    a2.annotate('', xy=(tau, ya), xytext=(ta, ya), arrowprops=dict(arrowstyle='<->', lw=0.8))
    a2.vlines(ta, ya, I[ta], color='0.4', lw=0.5, ls=':')
    a2.text(ta - 2, ya, 'час випередження ℓ', fontsize=D.FS_SMALL, ha='right', va='center')
    a2.set_xlim(70, n - 1)
    a2.set_xlabel('дні календаря ряду')
    a2.set_ylabel('індикатор $I_t$, ум. од.')
    a2.set_yticks([])
    a2.set_xticks([tau - Hh, tau - h, tau])
    a2.set_xticklabels(['τ − H', 'τ − h', 'τ'])
    D.plain(a2)
    D.save(f, F / 'fig2_5b.png')
print('ok')
