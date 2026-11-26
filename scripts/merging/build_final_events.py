"""Финальный датасет: посты-мероприятия из llm_topics_*.csv + тип учреждения и регион паблика.

Шаги:
1. тип учреждения — из data/orgs/institutions.csv (export_final.py: название, ИНН, ОКВЭД, ручная разметка);
   паблики, которых там нет, — по ключевым словам в названии (get_sites.ClassifyInstitution + стоп-слова export_final);
2. регион — из reference_publics.csv; если его нет — по городу ВК (city_id), если почти все паблики
   этого города с известным регионом относятся к одному региону;
3. оставляем школы, детсады, объединения при них, колледжи и вузы; убираем дубли постов;
   заново разбираем форматы из ответа модели (category_ids без цифр из свободного текста формата 8).

Результат: data/events/final/publics.csv (паблики) и data/events/final/events.csv.gz (посты).
"""
import glob
import os
import re
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from build_reference import LearnMap, GENERAL  # noqa: E402
from export_final import NOT_SCHOOL, STRICT_NOT_SCHOOL, PROFESSIONAL, KINDERGARTEN_NAME, TYPE_NAMES, SCHOOL_TYPES, \
    HigherType  # noqa: E402
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scraping-vk'))
import get_sites  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
TOPICS = sorted(glob.glob(os.path.join(ROOT, 'data', 'events', 'topics', 'llm_topics_*.csv')),
                key=lambda p: int(re.search(r'_(\d+)\.csv$', p).group(1)))
INSTITUTIONS_FILE = os.path.join(ROOT, 'data', 'orgs', 'institutions.csv')
REFERENCE_FILE = os.path.join(ROOT, 'data', 'orgs', 'reference_publics.csv')
KIND_FILE = os.path.join(ROOT, 'data', 'vk', 'public_kind.csv')
OUT_DIR = os.path.join(ROOT, 'data', 'events', 'final')
PUBLICS_FILE = os.path.join(OUT_DIR, 'publics.csv')
EVENTS_FILE = os.path.join(OUT_DIR, 'events.csv.gz')

# мусор (музыкальные и спортивные школы, доп. образование, курсы, органы управления) — «другое», не берём
KEEP_TYPES = SCHOOL_TYPES + ['колледж', 'вуз']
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
        kind = 'другое'
    else:
        kind = TYPE_NAMES.get(get_sites.ClassifyInstitution(name), 'другое')
    # колледжи и вузы ищем только среди не-школ: «Университетская гимназия» — школа
    return HigherType(name) or kind if kind == 'другое' else kind


# мусор по названию или описанию: доп. образование (ДШИ, ДМШ, спорт, ДДТ, ЦДО), методцентры (ДПО), воскресные школы
NOT_EDUCATION = re.compile(r'дополнительн\w* (?:образовани|общеобразовательн\w* программ|профессиональн)|внешкольн'
                           r'|воскресн\w* школ|олимпийск\w* резерв|методическ\w* центр|\bМ[АБК]?ОУ\s?ДОД?\b|\bДОД\b'
                           r'|оснащени|оборудовани|поставля|магазин|детск\w* дом\b|без попечения',
                           re.IGNORECASE)
# дошкольное отделение школы: «ДО «Березка» МОУ Синьковская СОШ», «МБОУ лицей №3 с ДО» («ДО» — с учётом регистра)
PRESCHOOL_DEPARTMENT = re.compile(r'дошкольн\w* (?:отделени|групп|образовани)|детск\w* сад|\bд/с\b', re.IGNORECASE)
PRESCHOOL_SHORT = re.compile(r'\bДО\b')
# «ДО» сразу после формы учреждения — дополнительное образование: МБУ ДО, ГБУ ДО, МАОУ ДО, МКОО ДО, АНО ДО, МАУДО
ADDITIONAL_PREFIX = re.compile(r'\b(?:[А-ЯЁ]{1,7}[УО]|АНО|ЧУ)\s*ДОД?\b|\b[А-ЯЁ]{1,6}УДОД?\b')
# слова, без которых «МБОУ …» с описанием доп. образования не считаем школой («МБОУ СРЦДТ»)
STRONG_SCHOOL = re.compile(r'СОШ|ООШ|НОШ|\bСШ\b|(?<!Д)ШИ\b|школ|гимнази|лице[йя]|детск\w* сад|ДОУ', re.IGNORECASE)
# официальная форма учреждения в описании — только тогда описанию верим
LEGAL_FORM = re.compile(r'(?:муниципальн|государствен|федеральн)\w*\s+(?:\w+\s+){0,3}(?:общеобразовательн|дошкольн'
                        r'|профессиональн)\w*\s+(?:образовательн\w*\s+)?(?:учреждени|организаци)'
                        r'|\b(?:[МГ][АБК]?ОУ|МОУ|[МГ][АБК]?ДОУ|МДОУ|[ГО]?[АБК]?П?ОУ)\b|филиал\w* М?[АБК]?ОУ', re.IGNORECASE)
# объединения при учреждении: отряды, «Движение первых», классы, клубы, медиацентры, библиотеки
ASSOCIATION = re.compile(r'отряд|юнарм|движени\w* перв|первичн\w* отделени|навигатор|\bкласс|\b(?:[1-9]|1[01])-?[А-Га-г]\b|клуб|\bВПК\b'
                         r'|медиа|библиотек|актив|точка роста|пресс-центр|музей|совет|РДДМ|орлята|волонт', re.IGNORECASE)
ATTACHED = {'школа': 'объединение при школе', 'школа_детсад': 'объединение при школе', 'детсад': 'объединение при детсаде'}


def Garbage(text):
    """Явный мусор: доп. образование, ДШИ, спорт, методцентры, воскресные школы, поставщики"""
    return bool(NOT_EDUCATION.search(text) or ADDITIONAL_PREFIX.search(text) or STRICT_NOT_SCHOOL.search(text))


def NotEducation(text):
    return Garbage(text) or bool(NOT_SCHOOL.search(text) and not KINDERGARTEN_NAME.search(text)
                                 and not PRESCHOOL_DEPARTMENT.search(text))


def Recheck(name, description):
    """Тип для паблика из «другого» по текущему названию из постов и описанию; None — остаётся мусором"""
    name = name if isinstance(name, str) else ''
    desc = re.sub(r'\s+', ' ', description)[:300] if isinstance(description, str) else ''
    if Garbage(name):
        return None
    # классификатор get_sites считает любое «ДО» доп. образованием; здесь это уже проверено в Garbage
    kind = TypeByName(re.sub(r'\bДО\b', ' ', name, flags=re.IGNORECASE))
    if kind in ('колледж', 'вуз'):
        return kind
    if kind in ATTACHED:
        # «Школа хореографии», «Школа каратэ» — не школы: нужны признаки общеобразовательной (СОШ, №, лицей, МБОУ)
        if kind != 'детсад' and not GENERAL.search(name):
            return 'детсад' if KINDERGARTEN_NAME.search(name) else None
        # «ГБУ РК "Кочпонский интернат"» — интернат соцзащиты, не школа
        if 'интернат' in name.lower() and 'школ' not in name.lower() and kind != 'детсад':
            return None
        if not STRONG_SCHOOL.search(name) and Garbage(desc):
            return None
        if ASSOCIATION.search(name):
            return ATTACHED[kind]
        if kind != 'детсад' and (PRESCHOOL_DEPARTMENT.search(name) or PRESCHOOL_SHORT.search(name)):
            return 'детсад'
        return kind
    # «Навигаторы детства «БГЛ №2»» — объединение, школа названа номером
    if ASSOCIATION.search(name) and GENERAL.search(name) and not NotEducation(name) and not Garbage(desc):
        return 'объединение при школе'
    if NotEducation(name) or not desc:
        return None
    # колледж с аббревиатурой вместо названия: «ЛТПИТУ» — «Официальная группа Лебедянского техникума…»
    higher = HigherType(desc)
    if higher:
        return higher
    if NotEducation(desc):
        return None
    kind = TypeByName(desc)
    if kind not in ATTACHED:
        return None
    if LEGAL_FORM.search(desc):
        # отряд или класс при школе, у которого школа названа только в описании
        return ATTACHED[kind] if ASSOCIATION.search(name) else kind
    # «ОБДОРКА» — «Классная группа 8Б _Обдорская гимназия»
    if ASSOCIATION.search(name + ' ' + desc) and GENERAL.search(desc):
        return ATTACHED[kind]
    return None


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
    # вторая проверка «другого»: паблики переименовываются (в institutions.csv «ЯИВТ им. Беринга», в постах —
    # «ЯИВТ (Якутский институт водного транспорта)»), у колледжей бывает только аббревиатура, «ДО» у школ —
    # дошкольное отделение; ручную метку «нерелевантный» не трогаем
    kind = pd.read_csv(KIND_FILE).assign(id=lambda d: d['id'].abs()).set_index('id')['public_kind']
    other = (publics['institution_type'] == 'другое') & (publics.index.map(kind) != 'нерелевантный')
    rechecked = pd.Series([Recheck(n, d) for n, d in zip(publics.loc[other, 'public_name'],
                                                          publics.loc[other, 'public_description'])],
                          index=publics.index[other]).dropna()
    publics.loc[rechecked.index, 'institution_type'] = rechecked
    publics.loc[rechecked.index, 'type_source'] = 'recheck'
    print(f"Пабликов: {len(publics)}; тип из institutions.csv: {known.sum() - len(rechecked)}, "
          f"по названию: {(~known).sum()}, возвращено из «другого» по названию и описанию: {len(rechecked)}")
    print(rechecked.value_counts().to_string())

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
    print(f"\nПостов: {stats['всего']}; дублей {stats['дубли']}; мусор (не учебные заведения) {stats['не учреждение']}; "
          f"осталось {kept}")
    print(f"Исправлено category_ids: {changed}")


if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    publics = BuildPublics()
    publics.to_csv(PUBLICS_FILE, index=False)
    print(f"Сохранено {len(publics)} пабликов в {PUBLICS_FILE}")
    BuildEvents(set(publics.loc[publics['kept'], 'id']))
    print(f"Сохранено в {EVENTS_FILE}")
