"""Численность населения и несовершеннолетних (0–17 лет) по регионам на 1 января 2024 г. для карты обзора:
minors.csv рядом с этим скриптом. Карта показывает мероприятия на 10 тыс. несовершеннолетних (dashboard_view.RegionMap).

Источник — бюллетень Росстата «Численность населения Российской Федерации по полу и возрасту на 1 января 2024 года»
(rosstat.gov.ru/compendium/document/13284), таблицы 2.x.y по субъектам с однолетними возрастами. Сайт Росстата и ЕМИСС
не отдают файлы на иностранные адреса, поэтому архив берётся из копии в Wayback Machine (SOURCE). Архив — RAR5:
распаковывается bsdtar (есть в macOS). Несовершеннолетние — сумма однолетних возрастов от «до 1» до 17, население — строка «Всего».

Архангельская и Тюменская области берутся без автономных округов: Ненецкий АО, ХМАО и ЯНАО в базе — отдельные
регионы. Названия сводятся к названиям базы (event_publics.region).

    python rag_tool/app/map/build_minors.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from i18n import REGIONS_EN  # noqa: E402  (ключи — названия регионов в базе)

SOURCE = ('https://web.archive.org/web/20250404063243id_/'
          'https://www.rosstat.gov.ru/storage/mediabank/bul_chislen_nasel-pv_01-01-2024.rar')
OUT = HERE / 'minors.csv'
DB_REGIONS = set(REGIONS_EN) | {'Республика Крым', 'город Севастополь'}

# название в бюллетене -> название в базе, где они расходятся
RENAME = {'г. Москва': 'город Москва', 'г. Санкт-Петербург': 'город Санкт-Петербург', 'г. Севастополь': 'город Севастополь',
          'Архангельская область без автономии': 'Архангельская область',
          'Тюменская область без автономий': 'Тюменская область',
          'Кемеровская область – Кузбасс': 'Кемеровская область',
          'Республика Северная Осетия – Алания': 'Республика Северная Осетия - Алания',
          'Ханты-Мансийский автономный округ – Югра': 'Ханты-Мансийский автономный округ - Югра'}
SKIP = {'Архангельская область', 'Тюменская область'}  # с автономными округами — вместо них «без автономий»


def Table(path, sheet):
    df = pd.read_excel(path, sheet_name=sheet, header=None)
    name = ' '.join(str(df.iloc[1, 0]).split())
    first = df[0].astype(str).str.strip()
    total = int(df.loc[first == 'Всего', 1].iloc[0])
    ages = df[first.isin(['до 1'] + [str(a) for a in range(1, 18)])]  # возраст 0 подписан «до 1»
    assert len(ages) == 18, (sheet, name, len(ages))
    return name, total, int(ages[1].astype(int).sum())


def Main():
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / 'bulletin.rar'
        r = requests.get(SOURCE, timeout=600)
        r.raise_for_status()
        archive.write_bytes(r.content)
        subprocess.run(['bsdtar', '-xf', str(archive), '-C', tmp], check=True)
        book = next(Path(tmp).glob('*.xlsx'))
        sheets = [s for s in pd.ExcelFile(book).sheet_names if s.startswith('2.') and s.count('.') == 3]
        rows = []
        for sheet in sheets:
            name, total, minors = Table(book, sheet)
            if name in SKIP:
                continue
            rows.append({'region': RENAME.get(name, name), 'population': total, 'minors': minors})
    df = pd.DataFrame(rows).sort_values('region')
    unknown = set(df.region) - DB_REGIONS
    assert not unknown, unknown
    assert df.region.is_unique and len(df) == 85, len(df)
    df.to_csv(OUT, index=False)
    print(f'{OUT}: {len(df)} регионов, население {df.population.sum():,}, несовершеннолетние {df.minors.sum():,} '
          f'({df.minors.sum() / df.population.sum():.1%}); нет в бюллетене: {sorted(DB_REGIONS - set(df.region))}')


if __name__ == '__main__':
    Main()
