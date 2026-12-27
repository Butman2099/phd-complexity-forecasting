"""Копіювання даних і готових результатів з робочих тек автора в теки репозиторію.

Репозиторій не містить рядів цін, індикаторів і прогнозів (README, «What is not included»), тому після клонування ноутбуки
не мають що показувати. Є два шляхи: перерахувати все з початку (кілька годин для розділу 2 і понад 100 годин відеокарти
для розділу 3) або взяти готові файли. Цей скрипт робить друге: бере файли з тек «Розділ 2_дані» і «Розділ 3_дані».

  - Наявні файли не перезаписуються: копіюється лише те, чого бракує. Ключ --update замінює раніше скопійовані дані, але
    ніколи не змінює файлів самого репозиторію (коду, протоколів, файлів фіксації, каталогу подій).
  - Прогнози моделей (chapter3/results, близько 46 тисяч файлів, 1,5 ГБ) не копіюються, а під'єднуються посиланням на теку
    (з'єднання каталогів у Windows, символічне посилання в Linux); ключ --copy-results копіює їх.
  - Файли .gitignore не дають скопійованим даним потрапити в git.

Запуск: python common/import_results.py [тека з «Розділ 2_дані» і «Розділ 3_дані»] [--update] [--copy-results] [--dry]
Без шляху скрипт шукає ці теки в батьківських теках репозиторію.
"""

import os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {'chapter2': 'Розділ 2_дані', 'chapter3': 'Розділ 3_дані'}
KEEP = {
    'events/prev_catalogs.csv',
    'events/triggers.csv',
    'events/catalog_all.csv',
    'events/catalog_main_final.csv',
}  # є в репозиторії
# що копіюється: тека розділу → (тека, шаблони файлів)
WHAT = {
    'chapter2': [
        ('data', ['raw_*', 'series_*.csv', 'quality.json']),
        ('events', ['*.csv', '*.json']),
        ('indicators', ['*_indicators.parquet', 'check_labs.csv', 'qc_summary.csv', 'lab*.csv']),
        ('validation', ['results_*.csv', 'sens_*.csv', 'reaction_*.csv', 'bubble_groups*.csv', 'ch22_*', 'ch23_*', 'protocol_sim*.csv', 'summary.json']),
        ('validation/p4', ['regime_*.csv', 'p4_*.csv', 'p4_summary.json', 'p4_loader_check.json']),
    ],
    'chapter3': [
        ('data', ['*.parquet', '*.json']),
        ('features', ['*.parquet', '*.csv', '*.json']),
        ('labels', ['*.parquet', '*.csv']),
        ('labels/u3', ['*']),
        ('folds', ['*.json', '*.csv']),
        ('analysis/u3', ['*.csv', '*.json', '*.md']),
    ],
}  # fmt: skip
# результати, що в робочих теках мають іншу назву. Гіпотезу H4 у дисертації перевірено за залишком після вилучення лише
# зміни Δα; у робочій теці ці файли мають позначку _v0_dalpha_only
H4 = {
    f'validation/results_h4{a}_v0_dalpha_only.csv': f'validation/results_h4{a}.csv'
    for a in ('', '_SPX', '_BTC', '_BRENT')
}
RENAME = {
    'chapter2': H4,
    'chapter3': {
        'analysis/vol/pk.csv': 'analysis/u3/pk.csv',
        'analysis/u3/p2_redundancy.csv': 'analysis/u3/indicator_redundancy.csv',
    },
}
SKIP = ('_v0_', 'iaaft', 'p2_redundancy')


def find_source(argv):
    """Тека, у якій лежать «Розділ 2_дані» і «Розділ 3_дані»."""
    given = [a for a in argv if not a.startswith('--')]
    places = [Path(given[0])] if given else list(ROOT.parents)
    for p in places:
        if (p / NAMES['chapter2']).is_dir():
            return p
    return None


def link_dir(src, dst):
    """Посилання на теку: з'єднання каталогів у Windows (не потребує прав адміністратора), символічне — деінде."""
    if os.name == 'nt':
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(dst), str(src)], check=True, capture_output=True)
    else:
        os.symlink(src, dst, target_is_directory=True)


def main(argv):
    """Копіює файли, яких бракує, і друкує підсумок."""
    src, dry, copy_results, update = find_source(argv), *(k in argv for k in ('--dry', '--copy-results', '--update'))
    if src is None:
        print('Теки «Розділ 2_дані» не знайдено. Вкажіть шлях: python common/import_results.py "<тека>"')
        return 1
    total, size = 0, 0
    for ch, plan in WHAT.items():
        base = src / NAMES[ch]
        if not base.is_dir():
            print(f'{NAMES[ch]}: теки немає, розділ пропущено')
            continue
        jobs = {}
        for d, patterns in plan:
            for pat in patterns:
                for p in sorted((base / d).glob(pat)):
                    if p.is_file() and not any(x in p.name for x in SKIP):
                        jobs[f'{d}/{p.name}'] = p
        jobs.update({b: base / a for a, b in RENAME[ch].items() if (base / a).is_file()})
        n = 0
        for rel, a in jobs.items():
            b = ROOT / ch / rel
            if b.exists() and (rel in KEEP or not update):
                continue
            n, size = n + 1, size + a.stat().st_size
            if not dry:
                b.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(a, b)
        total += n
        print(f'{NAMES[ch]} → {ch}: файлів {"буде " if dry else ""}скопійовано {n}')
    res, dst = src / NAMES['chapter3'] / 'results', ROOT / 'chapter3' / 'results'
    if res.is_dir():
        have = dst.exists() and any(p.name != '.gitkeep' for p in dst.iterdir())
        if have:
            print('chapter3/results: прогнози вже є')
        elif dry:
            print('chapter3/results: буде', 'скопійовано' if copy_results else 'під’єднано посиланням')
        elif copy_results:
            shutil.copytree(res, dst, dirs_exist_ok=True)
            print('chapter3/results: скопійовано')
        else:
            for name in ('u3', 'vol_ml', 'vol_dl', 'vol_base', 'vol_ml_pk', 'vol_base_pk'):
                if (res / name).is_dir():
                    dst.mkdir(parents=True, exist_ok=True)
                    link_dir(res / name, dst / name)
            print('chapter3/results: під’єднано посиланнями (файли лишаються на місці)')
    print(f'Разом файлів: {total}, {size / 1e6:.0f} МБ')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
