"""Допоміжні функції ноутбуків: показати код із файлу, виконати скрипт, порівняти таблицю з надрукованою.

Ноутбуки не містять власних копій розрахункового коду: усі обчислення виконують файли chapter1/scripts, chapter2/scripts і
chapter3/scripts, а ноутбук показує потрібні функції з цих файлів, запускає скрипти і читає їхні результати. Тому код у
ноутбуці завжди збігається з кодом, яким отримано результати дисертації.

    header(файл)            пояснення з початку файлу: призначення, вхід, вихід, запуск
    code(файл, ім'я, ...)   текст функцій (або рядки «a:b») з файлу
    load(файл)              підключити файл як модуль (назви файлів починаються з цифр, тому звичайний import не діє)
    run(файл, ..., out=[])  виконати скрипт у теці розділу; якщо всі файли out уже є, скрипт не запускається
    check_table(номер)      таблиця дисертації, побудована з файлів результатів, і звірка з надрукованою
    fig(назва, ...)         готові рисунки з теки fig
    show(файл, n)           перші рядки файла результатів

Змінна середовища NB_FORCE=1 змушує run() виконувати скрипти навіть тоді, коли результати вже є.
"""

import ast, importlib.util, io, os, subprocess, sys, time
from pathlib import Path

import pandas as pd
from IPython.display import HTML, Image, Markdown, display

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'common'))
import tables  # noqa: E402

FORCE = os.environ.get('NB_FORCE') == '1'
USED = set()  # файли, показані або виконані в ноутбуці (для перевірки повноти в 00_start.ipynb)

pd.set_option('display.max_columns', 40)
pd.set_option('display.width', 180)


def _file(name):
    """Повний шлях до скрипту: '30_indicators.py' або 'uni/uni.py' шукається в scripts усіх розділів."""
    p = ROOT / name
    if p.is_file():
        USED.add(p.relative_to(ROOT).as_posix())
        return p
    hits = [q for ch in ('chapter1', 'chapter2', 'chapter3') for q in [ROOT / ch / 'scripts' / name] if q.is_file()]
    if len(hits) != 1:
        raise FileNotFoundError(f'{name}: знайдено файлів — {len(hits)}; вкажіть шлях від кореня репозиторію')
    USED.add(hits[0].relative_to(ROOT).as_posix())
    return hits[0]


def header(name):
    """Показати опис, з якого починається файл."""
    p = _file(name)
    doc = ast.get_docstring(ast.parse(p.read_text(encoding='utf-8'))) or 'Опису немає.'
    display(Markdown(f'**`{p.relative_to(ROOT).as_posix()}`**\n\n```text\n{doc}\n```'))


def code(name, *items):
    """Показати з файлу функції (за назвою), присвоєння (за назвою змінної) або рядки ('120:145')."""
    p = _file(name)
    text = p.read_text(encoding='utf-8')
    lines, tree, out = text.splitlines(), ast.parse(text), []
    for it in items:
        if ':' in it:
            a, b = map(int, it.split(':'))
            out.append('\n'.join(lines[a - 1 : b]))
            continue
        found = None
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == it:
                found = n
            elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == it for t in n.targets):
                found = found or n
        if found is None:
            raise NameError(f'{it} немає у файлі {name}')
        out.append('\n'.join(lines[found.lineno - 1 : found.end_lineno]))
    src = '\n\n\n'.join(out)
    display(Markdown(f'Файл `{p.relative_to(ROOT).as_posix()}`:\n\n```python\n{src}\n```'))


def load(name, alias=None):
    """Підключити скрипт як модуль."""
    p = _file(name)
    alias = alias or 'm_' + p.stem
    spec = importlib.util.spec_from_file_location(alias, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    sys.path.insert(0, str(p.parent))
    spec.loader.exec_module(mod)
    return mod


def chapter_of(name):
    """Тека розділу, до якого належить файл."""
    return ROOT / _file(name).relative_to(ROOT).parts[0]


def missing(ch, names):
    """Яких файлів результатів немає в теці розділу."""
    return [n for n in names if not (ch / n).exists()]


def run(name, *args, out=(), env=None, force=None, tail=12, takes=''):
    """Виконати скрипт з теки розділу. Якщо всі файли out уже є і не задано force, скрипт пропускається."""
    p, ch = _file(name), chapter_of(name)
    cmd = ' '.join([f'python scripts/{p.relative_to(ch / "scripts").as_posix()}', *map(str, args)])
    force = FORCE if force is None else force
    if out and not missing(ch, out) and not force:
        when = time.strftime('%d.%m.%Y %H:%M', time.localtime(max((ch / n).stat().st_mtime for n in out)))
        names = ', '.join(out) if len(out) < 4 else f'{out[0]} та інші, файлів: {len(out)}'
        print(f'✓ {cmd}\n  результати вже є ({when}): {names}')
        return
    print(f'▶ {cmd}' + (f'   (≈ {takes})' if takes else ''))
    t0 = time.time()
    # PYTHONUTF8: у Windows файли без зазначеного кодування інакше читалися б і писалися в cp1251
    e = dict(os.environ, PYTHONUTF8='1', **{k: str(v) for k, v in (env or {}).items()})
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        e.setdefault(k, '1')  # як у розрахунках дисертації: один потік на процес
    r = subprocess.run(
        [sys.executable, '-B', str(p), *map(str, args)],
        cwd=ch,
        env=e,
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
    )
    if tail:
        print('\n'.join('  ' + s[:170] for s in r.stdout.strip().splitlines()[-tail:]))
    if r.returncode:
        print(r.stderr[-3000:])
        raise RuntimeError(f'{cmd}: код завершення {r.returncode}')
    print(f'  виконано за {time.time() - t0:.0f} с')
    miss = missing(ch, out)
    if miss:
        raise FileNotFoundError(f'після виконання немає файлів: {miss}')


def check_table(number, rows=None):
    """Побудувати таблицю дисертації з файлів результатів, показати її і звірити з надрукованою."""
    t = tables.PRINTED[number]
    n, diff = tables.compare(number)
    df = tables.frame(number)
    display(Markdown(f'**Таблиця {number}.** {t["title"]}'))
    view = df if rows is None else df.head(rows)
    style = '<style scoped>td, th {text-align: left !important; vertical-align: top; font-size: 90%}</style>'
    import re

    html = view.to_html(index=False, escape=True, border=0)
    html = re.sub(r'_\{([^}]*)\}', r'<sub>\1</sub>', html)
    html = re.sub(r'\^\{([^}]*)\}', r'<sup>\1</sup>', html)
    display(HTML(style + html))
    more = f' Показано {len(view)} рядків з {len(df)}.' if len(view) < len(df) else ''
    if diff:
        display(Markdown(f'⚠ Звірено клітинок: {n}, розбіжностей: **{len(diff)}**.{more}'))
        for i, j, u, v in diff[:10]:
            print(f'  рядок {i + 1}, стовпець {j + 1}: розраховано «{u}», надруковано «{v}»')
    else:
        display(Markdown(f'✓ Звірено клітинок: {n}. Усі збігаються з надрукованими в дисертації.{more}'))


def fig(*names, width=860, dpi=128):
    """Показати готові рисунки fig/<назва>.png: частини одного рисунка складаються в рядки, пропорції між ними зберігаються."""
    from PIL import Image as PImage

    parts, lost = [], []
    for name in names:
        p = next(
            (
                q
                for ch in ('chapter1', 'chapter2', 'chapter3')
                for q in [ROOT / ch / 'fig' / f'{name}.png']
                if q.exists()
            ),
            None,
        )
        if p is None:
            lost.append(name)
            continue
        im = PImage.open(p).convert('RGB')
        k = min(dpi / 300, width / im.width)  # рисунки збережено з роздільністю 300 dpi
        parts.append(im.resize((round(im.width * k), round(im.height * k)), PImage.LANCZOS))
    if lost:
        print('немає рисунків', ', '.join(lost), '— виконайте скрипт рисунків')
    if not parts:
        return
    rows, x = [[]], 0
    for im in parts:
        if rows[-1] and x + im.width > width + 6:
            rows.append([])
            x = 0
        rows[-1].append(im)
        x += im.width + 6
    sheet = PImage.new(
        'RGB',
        (max(sum(i.width + 6 for i in r) for r in rows), sum(max(i.height for i in r) + 8 for r in rows)),
        'white',
    )
    y = 0
    for r in rows:
        x = 0
        for im in r:
            sheet.paste(im, (x, y))
            x += im.width + 6
        y += max(i.height for i in r) + 8
    b = io.BytesIO()
    sheet.quantize(128).save(b, 'PNG')
    display(Image(data=b.getvalue()))


def show(path, n=5, columns=None, **kw):
    """Показати перші рядки файла результатів (шлях від кореня репозиторію)."""
    p = ROOT / path
    if not p.exists():
        print(f'немає файла {path}')
        return None
    df = pd.read_parquet(p) if p.suffix == '.parquet' else pd.read_csv(p, **kw)
    print(f'{path}: {len(df)} рядків, {df.shape[1]} стовпців')
    display((df[columns] if columns else df).head(n))
