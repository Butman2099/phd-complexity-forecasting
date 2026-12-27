"""Спільний стиль рисунків дисертації (розділи 2 і 3, додаток Д).

SciencePlots (стилі 'science', 'no-latex') і шрифт Times New Roman; розміри задаються в сантиметрах. Рисунок
зберігається точно заданого розміру (300 dpi) і вставляється в документ без масштабування, тому шрифти на сторінці — 12
/ 11 пт.
Містить: setup() — параметри matplotlib; fig(), subplots(), save() — рисунок заданого розміру і збереження з десятковою
комою в підписах поділок; scheme(), box(), wbox(), arrow(), line(), text() — схеми в сантиметрових координатах.
Потрібні пакети matplotlib і SciencePlots і шрифт Times New Roman (у Windows є; у Linux — пакет шрифтів corefonts).
"""

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401  (реєструє стилі)
from matplotlib.ticker import ScalarFormatter, FuncFormatter

CM = 1 / 2.54
FULL = 16.5  # ширина рисунка на всю ширину тексту, см
HALF = 8.1  # ширина підрисунка в рядку з двох, см
FS, FS_TICK, FS_SMALL, FS_DENSE = 12, 11, 10, 9.5

# палітра SciencePlots (science): синій, зелений, жовтий, червоний, фіолетовий, сірий
C_BLUE, C_GREEN, C_ORANGE, C_RED, C_VIOLET, C_GRAY, C_LGRAY = (
    '#0C5DA5',
    '#00B945',
    '#FF9500',
    '#FF2C00',
    '#845B97',
    '#474747',
    '#9e9e9e',
)
INK = '#1a1a1a'
ASSET_COL = {'SPX': C_BLUE, 'BTC': C_ORANGE, 'BRENT': C_GREEN}


def setup(minor=True):
    """Параметри matplotlib: стиль SciencePlots, Times New Roman, розміри шрифтів, 300 dpi."""
    plt.style.use(['science', 'no-latex'])
    mpl.rcParams.update(
        {
            'font.family': 'serif',
            'font.serif': ['Times New Roman'],
            'mathtext.fontset': 'custom',
            'mathtext.rm': 'Times New Roman',
            'mathtext.it': 'Times New Roman:italic',
            'mathtext.bf': 'Times New Roman:bold',
            'mathtext.sf': 'Times New Roman',
            'mathtext.fallback': 'stix',
            'font.size': FS,
            'axes.titlesize': FS,
            'axes.labelsize': FS,
            'figure.titlesize': FS,
            'xtick.labelsize': FS_TICK,
            'ytick.labelsize': FS_TICK,
            'legend.fontsize': FS_TICK,
            'legend.title_fontsize': FS_TICK,
            'axes.linewidth': 0.6,
            'lines.linewidth': 1.1,
            'xtick.major.width': 0.6,
            'ytick.major.width': 0.6,
            'xtick.minor.visible': minor,
            'ytick.minor.visible': minor,
            'axes.titlepad': 4,
            'axes.labelpad': 3,
            'legend.handlelength': 1.6,
            'legend.borderaxespad': 0.3,
            'savefig.dpi': 300,
            'savefig.bbox': 'standard',
            'savefig.pad_inches': 0.0,
            'axes.unicode_minus': True,
            'figure.constrained_layout.use': False,
            'hatch.linewidth': 0.5,
        }
    )


def fig(w_cm=FULL, h_cm=8.0, **kw):
    """Рисунок заданого розміру в сантиметрах (constrained layout)."""
    kw.setdefault('layout', 'constrained')
    f = plt.figure(figsize=(w_cm * CM, h_cm * CM), **kw)
    if kw.get('layout') == 'constrained':
        f.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.03)
    return f


def subplots(nr=1, nc=1, w_cm=FULL, h_cm=8.0, **kw):
    """Рисунок з панелями заданого розміру в сантиметрах (constrained layout)."""
    kw.setdefault('layout', 'constrained')
    f, a = plt.subplots(nr, nc, figsize=(w_cm * CM, h_cm * CM), **kw)
    if kw.get('layout') == 'constrained':
        f.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.03)
    return f, a


class CommaFormatter(ScalarFormatter):
    """Десяткова кома в підписах поділок."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace('.', ',')

    def get_offset(self):
        return super().get_offset().replace('.', ',')


def comma(x, nd=None):
    """Число з десятковою комою і знаком «−»."""
    s = f'{x:.{nd}f}' if nd is not None else f'{x:g}'
    return s.replace('.', ',').replace('-', '−')


def fmt_comma(nd=None):
    """Форматувальник поділок з десятковою комою."""
    return FuncFormatter(lambda x, p: comma(x, nd))


def no_minor(ax, x=True, y=True):
    """Вимикає проміжні поділки."""
    if x:
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    if y:
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())


def plain(ax):
    """Без засічок угорі й праворуч і без мінорних (для категорійних осей, теплових карт)."""
    ax.tick_params(which='both', top=False, right=False)
    no_minor(ax)


def _commas(f):
    """Десяткова кома в стандартних форматувальниках усіх осей рисунка."""
    for ax in f.axes:
        for axis in (ax.xaxis, ax.yaxis):
            fm = axis.get_major_formatter()
            if type(fm) is ScalarFormatter:
                c = CommaFormatter(useOffset=fm.get_useOffset(), useMathText=False)
                c.set_powerlimits((-4, 5))
                axis.set_major_formatter(c)


def save(f, path, dpi=300):
    """Збереження рисунка (300 dpi) з десятковою комою; друкує розмір у сантиметрах."""
    _commas(f)
    f.savefig(path, dpi=dpi)
    w, h = f.get_size_inches() / CM
    plt.close(f)
    print(
        f'{path}: {w:.1f} × {h:.1f} см'
        + (
            f'; шрифт зменшено в {len(FIT_LOG)} блоках: ' + '; '.join(f'{a!r} {b}→{c}' for a, b, c in FIT_LOG)
            if FIT_LOG
            else ''
        )
    )
    FIT_LOG.clear()
    return w, h


# ---------------- схеми: координати в сантиметрах, початок — лівий верхній кут
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def scheme(w_cm=FULL, h_cm=10.0):
    """Порожній рисунок для схеми: координати в сантиметрах, початок — лівий верхній кут."""
    f = plt.figure(figsize=(w_cm * CM, h_cm * CM))
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_cm)
    ax.set_ylim(h_cm, 0)
    ax.axis('off')
    return f, ax


def box(
    ax,
    x,
    y,
    w,
    h,
    txt='',
    fs=11,
    bold=False,
    italic=False,
    fc='white',
    ec=INK,
    lw=0.7,
    ls='-',
    ha='center',
    va='center',
    r=0.12,
    color=INK,
    ls_text=1.15,
    z=2,
    pad=0.15,
):
    """Прямокутник (x, y — лівий верхній кут, см) з текстом по центру."""
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    if txt:
        tx = x + w / 2 if ha == 'center' else (x + pad if ha == 'left' else x + w - pad)
        ty = y + h / 2 if va == 'center' else (y + pad if va == 'top' else y + h - pad)
        t = ax.text(
            tx,
            ty,
            txt,
            ha=ha,
            va=va,
            fontsize=fs,
            fontweight='bold' if bold else 'normal',
            fontstyle='italic' if italic else 'normal',
            linespacing=ls_text,
            color=color,
            zorder=z + 1,
        )
        fit_text(ax, t, w - 2 * pad, h - 2 * pad * 0.6)
    return p


FIT_LOG = []


def fit_text(ax, t, wmax, hmax, fs_min=9.0):
    """Зменшує шрифт тексту, доки він не вміститься в wmax × hmax см (не менше fs_min)."""
    f = ax.figure
    r = f.canvas.get_renderer()
    fs0 = t.get_fontsize()
    while True:
        bb = t.get_window_extent(r)
        wc, hc = bb.width / f.dpi * 2.54, bb.height / f.dpi * 2.54
        if (wc <= wmax and hc <= hmax) or t.get_fontsize() <= fs_min:
            break
        t.set_fontsize(t.get_fontsize() - 0.25)
    if t.get_fontsize() < fs0:
        FIT_LOG.append((t.get_text()[:40].replace('\n', ' '), fs0, t.get_fontsize()))
    if wc > wmax + 0.02 or hc > hmax + 0.02:
        print(f'  !! не вміщується: {t.get_text()[:50]!r} ({wc:.2f}×{hc:.2f} > {wmax:.2f}×{hmax:.2f})')


def text(ax, x, y, s, fs=11, **kw):
    """Текст у сантиметрових координатах схеми."""
    kw.setdefault('ha', 'center')
    kw.setdefault('va', 'center')
    kw.setdefault('color', INK)
    return ax.text(x, y, s, fontsize=fs, **kw)


def arrow(ax, x1, y1, x2, y2, lw=0.8, style='-|>', ls='-', color=INK, cs='arc3,rad=0', ms=9, z=1):
    """Стрілка між двома точками схеми."""
    a = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        mutation_scale=ms,
        lw=lw,
        ls=ls,
        color=color,
        connectionstyle=cs,
        shrinkA=0,
        shrinkB=0,
        zorder=z,
    )
    ax.add_patch(a)
    return a


def line(ax, xs, ys, lw=0.6, color=INK, ls='-', z=1):
    """Лінія схеми."""
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle='butt')


def wrap(ax, s, wmax_cm, fs=11, bold=False):
    """Переносить рядки тексту s (явні \\n зберігаються) так, щоб ширина не перевищувала wmax_cm при шрифті fs."""
    f = ax.figure
    r = f.canvas.get_renderer()
    t = ax.text(0, 0, '', fontsize=fs, fontweight='bold' if bold else 'normal')

    def width(x):
        t.set_text(x)
        return t.get_window_extent(r).width / f.dpi * 2.54

    out = []
    for para in s.split('\n'):
        words = para.split(' ')
        line = ''
        for w_ in words:
            cand = (line + ' ' + w_).strip()
            if line and width(cand) > wmax_cm:
                out.append(line)
                line = w_
            else:
                line = cand
        out.append(line)
    t.remove()
    return '\n'.join(out)


def wbox(ax, x, y, w, h, txt, fs=10, title=None, pad=0.18, **kw):
    """Прямокутник з автоматичним переносом тексту; title — напівжирний перший рядок."""
    body = wrap(ax, txt, w - 2 * pad, fs)
    if title:
        tl = wrap(ax, title, w - 2 * pad, fs, bold=True)
        p = box(ax, x, y, w, h, '', **kw)
        nt = tl.count('\n') + 1
        nb = body.count('\n') + 1
        lh = fs / 72 * 2.54 * 1.17
        y0 = y + h / 2 - (nt + nb) * lh / 2
        ax.text(
            x + w / 2,
            y0,
            tl,
            ha='center',
            va='top',
            fontsize=fs,
            fontweight='bold',
            linespacing=1.1,
            color=INK,
            zorder=3,
        )
        ax.text(
            x + w / 2, y0 + nt * lh, body, ha='center', va='top', fontsize=fs, linespacing=1.12, color=INK, zorder=3
        )
        need = (nt + nb) * lh + 2 * pad * 0.6
        if need > h + 0.02:
            print(f'  !! не вміщується по висоті: {title!r} ({need:.2f} > {h:.2f})')
        return p
    return box(ax, x, y, w, h, body, fs=fs, pad=pad, **kw)
