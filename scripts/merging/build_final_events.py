"""Финальный датасет: посты-мероприятия из llm_topics_*.csv + тип учреждения и регион паблика.

Шаги:
1. тип учреждения — из data/orgs/institutions.csv (export_final.py: название, ИНН, ОКВЭД, ручная разметка);
   паблики, которых там нет, — по ключевым словам в названии (get_sites.ClassifyInstitution + стоп-слова export_final);
2. регион — из reference_publics.csv; если его нет — по городу ВК (city_id), если почти все паблики
   этого города с известным регионом относятся к одному региону;
3. оставляем только школы, детсады и объединения при них; убираем дубли постов;
   заново разбираем форматы из ответа модели (category_ids без цифр из свободного текста формата 8).

Результат: data/events/final/publics.csv (паблики) и data/events/final/events.csv.gz (посты).
"""
import glob
import os
import re
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from build_reference import LearnMap  # noqa: E402
from export_final import NOT_SCHOOL, STRICT_NOT_SCHOOL, PROFESSIONAL, KINDERGARTEN_NAME, TYPE_NAMES  # noqa: E402
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scraping-vk'))
import get_sites  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
TOPICS = sorted(glob.glob(os.path.join(ROOT, 'data', 'events', 'topics', 'llm_topics_*.csv')),
                key=lambda p: int(re.search(r'_(\d+)\.csv$', p).group(1)))
INSTITUTIONS_FILE = os.path.join(ROOT, 'data', 'orgs', 'institutions.csv')
REFERENCE_FILE = os.path.join(ROOT, 'data', 'orgs', 'reference_publics.csv')
OUT_DIR = os.path.join(ROOT, 'data', 'events', 'final')
PUBLICS_FILE = os.path.join(OUT_DIR, 'publics.csv')
EVENTS_FILE = os.path.join(OUT_DIR, 'events.csv.gz')

KEEP_TYPES = ['школа', 'детсад', 'школа_детсад', 'объединение при школе', 'объединение при детсаде']
POST_COLUMNS = ['id', 'owner_id', 'post_id', 'post_date', 'post_text', 'category_ids', 'llm_response_topic']
PUBLIC_COLUMNS = ['owner_id', 'public_name', 'public_description', 'city_id', 'city_name']
CHUNK = 200_000
# ответ классификатора: «3, 1», «8 (свободный текст), 7» или «8 (обрезанный текст…»;
# цифры в скобках — часть текста («Зарница 2.0», «Пост №1»), а не форматы
PARENS = re.compile(r'\([^)]*\)?')
ID_LIST = re.compile(r'^[\s,;.]*(?:[1-8](?!\d)[\s,;.]*)+$')
LEADING_ID = re.compile(r'^\s*([1-8])(?!\d)')


def ParseCategories(answer):
    """Номера форматов 1–8 в порядке ответа модели; если ответ не список — только первая цифра"""
    if not isinstance(answer, str):
        return None
    # после списка модель иногда пишет «Пояснение выбора темы…» с новой строки
    text = PARENS.sub(' ', answer).strip().split('\n')[0]
    if ID_LIST.match(text):
        ids = re.findall(r'[1-8]', text)
    else:
        first = LEADING_ID.match(text)
        ids = [first.group(1)] if first else []
    return ','.join(dict.fromkeys(ids)) or None


def IdSet(ids):
    return frozenset(ids.split(',')) if isinstance(ids, str) else frozenset()


def TypeByName(name):
    """Тип по названию для пабликов, которых нет в institutions.csv"""
    name = name if isinstance(name, str) else ''
    if (NOT_SCHOOL.search(name) or STRICT_NOT_SCHOOL.search(name) or PROFESSIONAL.search(name)) \
            and not KINDERGARTEN_NAME.search(name):
        return 'другое'
    return TYPE_NAMES.get(get_sites.ClassifyInstitution(name), 'другое')


def ReadPublics():
    """Один проход по всем файлам: метаданные пабликов и число постов"""
    parts = []
    for path in TOPICS:
        for chunk in pd.read_csv(path, usecols=PUBLIC_COLUMNS, chunksize=CHUNK):
            parts.append(chunk)
    posts = pd.concat(parts)
    posts['id'] = posts['owner_id'].abs()
    publics = posts.groupby('id').agg(
        public_name=('public_name', 'last'), public_description=('public_description', 'last'),
        city_id=('city_id', lambda s: s.dropna().iloc[-1] if s.notna().any() else None),
        city_name=('city_name', lambda s: s.dropna().iloc[-1] if s.notna().any() else None),
        n_posts=('id', 'size'))
    return publics


def BuildPublics():
    publics = ReadPublics()
    inst = pd.read_csv(INSTITUTIONS_FILE, dtype={'inn': str}).assign(id=lambda d: d['id'].abs()).set_index('id')
    ref = pd.read_csv(REFERENCE_FILE, usecols=['id', 'region']).assign(id=lambda d: d['id'].abs()).set_index('id')

    publics = publics.join(inst[['institution_type', 'inn', 'site']])
    known = publics['institution_type'].notna()
    publics['type_source'] = known.map({True: 'institutions', False: 'name'})
    publics.loc[~known, 'institution_type'] = publics.loc[~known, 'public_name'].map(TypeByName)
    print(f"Пабликов: {len(publics)}; тип из institutions.csv: {known.sum()}, по названию: {(~known).sum()}")

    publics = publics.join(ref)
    publics['region_source'] = publics['region'].notna().map({True: 'reference', False: None})
    # регион по городу ВК: учимся на пабликах с известным регионом
    by_city = publics['city_id'].map(LearnMap(publics['city_id'], publics['region']))
    filled = publics['region'].isna() & by_city.notna()
    publics.loc[filled, 'region'] = by_city[filled]
    publics.loc[filled, 'region_source'] = 'city'
    print(f"Регион: из reference_publics {(publics['region_source'] == 'reference').sum()}, "
          f"по городу {filled.sum()}, неизвестен {publics['region'].isna().sum()}")

    publics['city_id'] = publics['city_id'].astype('Int64')
    publics['kept'] = publics['institution_type'].isin(KEEP_TYPES)
    print('\nТипы (паблики / посты):')
    print(publics.groupby('institution_type')['n_posts'].agg(['size', 'sum']).to_string())
    return publics.reset_index()


def BuildEvents(kept_ids):
    seen = set()
    stats = {'всего': 0, 'дубли': 0, 'не учреждение': 0}
    changed = 0
    first = True
    for path in TOPICS:
        for chunk in pd.read_csv(path, usecols=POST_COLUMNS, dtype={'category_ids': str}, chunksize=CHUNK):
            stats['всего'] += len(chunk)
            dup = chunk['id'].isin(seen) | chunk['id'].duplicated()
            stats['дубли'] += dup.sum()
            chunk = chunk[~dup]
            seen.update(chunk['id'])
            other = ~chunk['owner_id'].abs().isin(kept_ids)
            stats['не учреждение'] += other.sum()
            chunk = chunk[~other].copy()
            new = chunk['llm_response_topic'].map(ParseCategories)
            changed += (new.map(IdSet) != chunk['category_ids'].map(IdSet)).sum()
            chunk['category_ids'] = new
            chunk.to_csv(EVENTS_FILE, mode='w' if first else 'a', header=first, index=False, compression='gzip')
            first = False
        print(f"{os.path.basename(path)}: обработано {stats['всего']}")
    kept = stats['всего'] - stats['дубли'] - stats['не учреждение']
    print(f"\nПостов: {stats['всего']}; дублей {stats['дубли']}; не школы и детсады {stats['не учреждение']}; "
          f"осталось {kept}")
    print(f"Исправлено category_ids: {changed}")


if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    publics = BuildPublics()
    publics.to_csv(PUBLICS_FILE, index=False)
    print(f"Сохранено {len(publics)} пабликов в {PUBLICS_FILE}")
    BuildEvents(set(publics.loc[publics['kept'], 'id']))
    print(f"Сохранено в {EVENTS_FILE}")
