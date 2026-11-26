import os
import re
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from build_reference import GENERAL  # noqa: E402
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scraping-sites'))
import get_sveden  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
ORGS = os.path.join(ROOT, 'data', 'orgs')
VK = os.path.join(ROOT, 'data', 'vk')
REFERENCE_FILE = os.path.join(ORGS, 'reference_publics.csv')
DADATA_FILE = os.path.join(ORGS, 'dadata.csv')
INSTITUTIONS_FILE = os.path.join(ORGS, 'institutions.csv')
SUMMARY_FILE = os.path.join(ORGS, 'sites_data_summary.csv')
DIRECTORS_FILE = os.path.join(ORGS, 'director_dates.csv')
DIRECTOR_YEARS_FILE = os.path.join(ORGS, 'director_years.csv')
# ручная разметка пабликов: учреждение / объединение при учреждении / страница педагога / нерелевантный
KIND_FILE = os.path.join(VK, 'public_kind.csv')

TYPE_NAMES = {'school': 'школа', 'kindergarten': 'детсад', 'school_kindergarten': 'школа_детсад'}

# не общеобразовательные учреждения — исключаем, даже если ИНН есть (кроме общеобразовательного ОКВЭД + СОШ/лицей в названии)
NOT_SCHOOL = re.compile(
    r'школ\w* искусств|\bД[ШМХ]ШИ?\b|музыкальн|хоров\w* школ|художественн\w* (?:школ|лице)|хореографическ\w* (?:школ|ансамбл|коллектив)'
    r'|\bС?ДЮСШ|\bСШОР\b|спортивн\w* школ|олимпийск\w* резерв|футбольн\w* школ|школ\w* хокке|кунг-?фу|автошкол|ДОСААФ|парашют'
    r'|английск\w* школ|школ\w* (?:иностранн\w* )?язык|\bЦДОД?\b|\bЦВР\b|\bДДТ\b|\bДД?ЮТ\b|\bДЮЦ\b|\bДОД\b|\bДООЛ\b'
    r'|(?:дом|дворец|центр|академи)\w* (?:детского |юношеского |детского и юношеского |детского \(юношеского\) )?творчеств'
    r'|\b(?:МБУ|МАУ|МКУ|МБОУ|МАОУ|МКОУ|МОУ|ГБУ|ГБОУ)\s+ДО\b|\bМ[АБК]УДО\b|\bДПО\b|\bИМЦ\b|ППМС|ЦППМ|ЦППР|психолого-педагогическ'
    r'|центр\w* помощи|детск\w* дом\b(?!\W*школ)|техникум|колледж|управлени\w* образования|отдел\w* образования|\bРОО\b|\bЕДДС\b|\bЖКХ\b'
    r'|молод[её]жн\w* центр|ансамбл\w* танца|школа-студия|экономическ\w* школ|фриланс',
    re.IGNORECASE)
# не школы даже с признаками школы в названии (№, СШ): ДШИ, хоровые школы, доп. образование, «высшие школы» вузов
STRICT_NOT_SCHOOL = re.compile(r'школ\w* искусств|хоров\w* школ|\bМ[АБК]?УДО\b|высш\w* школ', re.IGNORECASE)
# профессиональные образовательные учреждения: ГБПОУ, БПОУ, ГАПОУ, КГБ ПОУ (с учётом регистра)
PROFESSIONAL = re.compile(r'(?<![А-ЯЁа-яё])[А-ЯЁ]{0,4}\s?П[АБК]?ОУ(?![а-яё])')
# колледжи и вузы — не мусор, а отдельные типы: ищем среди «другого» по названию паблика и юрлицу
COLLEGE = re.compile(r'колледж|техникум|училищ|\bСПО\b|профессиональн\w* (?:лице|училищ|образова)'
                     r'|центр\w* профессиональн|\b[А-ЯЁ]?ЦПО\b', re.IGNORECASE)
UNIVERSITY = re.compile(r'университет|институт|факультет|кафедр|\bвуз|высш\w* школ|студен|государственн\w* академи'
                        r'|академи\w* (?:наук|МВД|МЧС|ФСИН|ФСБ|гражданск|права|управлени|медицин|сельскохоз)'
                        r'|(?:инженерн|техническ|технологическ|президентск|аграрн|медицинск|педагогическ|ветеринарн'
                        r'|юридическ|экономическ|морск|авиацион|военн|театральн|художественн|музыкальн)\w* академи',
                        re.IGNORECASE)
# аббревиатуры вузов (МГУ, ТувГУ, ПГАУ, НГЛУ, СПбПУ, НИЯУ) и «ФГБОУ ВО»; без О и Б перед У — не ОГКОУ, ОГБУ
UNIVERSITY_ABBR = re.compile(r'\b[А-ЯЁ][А-ЯЁа-яё]{0,5}(?:Г[АВ-НП-ЯЁ]{0,2}У|ПУ|ЯУ)\b|\bФ[ГБАК]+ОУ\s*ВО\b|\bНИУ\b')
# не колледжи и не вузы, хотя похоже: повышение квалификации учителей, детские «академии» и «институты»
NOT_HIGHER = re.compile(r'развити\w* образовани|повышени\w* квалификаци|усовершенствовани\w* учител|ДПО\b|\bИРО\b|\bИПК\b|\bдетск|школьн|юн(?:ых|ого|арм)'
                        r'|\bдошкол|творчеств|талант', re.IGNORECASE)
# только для вузов: КГАУ «…дом-интернат» (ГАУ — гос. автономное учреждение), коммерческие курсы
NOT_UNIVERSITY = re.compile(r'интернат|обслуживан|социальн\w* защит|онлайн|online|\bочно\b|астролог|эзотер|нумеролог'
                            r'|психотерап|психоанализ|практическ\w* психолог|прикладн\w* психолог|\bтаро\b|коуч|курсы'
                            r'|драйв|вольн\w* университет|корпоративн|библии', re.IGNORECASE)
COLLEGE_OKVED = re.compile(r'^(?:85\.21|80\.22)')
UNIVERSITY_OKVED = re.compile(r'^(?:85\.22|80\.30)')
# типы, по которым строятся таблицы о школах и детсадах (ИНН, сайты, директора)
SCHOOL_TYPES = ['школа', 'детсад', 'школа_детсад', 'объединение при школе', 'объединение при детсаде']


def HigherType(name, org_name='', okved=''):
    """колледж / вуз по названию паблика, названию юрлица и ОКВЭД; None — не колледж и не вуз"""
    name, org_name, okved = (x if isinstance(x, str) else '' for x in (name, org_name, okved))
    if NOT_HIGHER.search(name):
        return None
    if COLLEGE.search(name) or PROFESSIONAL.search(name) or COLLEGE_OKVED.match(okved) \
            or 'ПРОФЕССИОНАЛЬН' in org_name.upper():
        return 'колледж'
    if NOT_UNIVERSITY.search(name):
        return None
    if UNIVERSITY.search(name) or UNIVERSITY_ABBR.search(name) or UNIVERSITY_OKVED.match(okved) \
            or 'ВЫСШЕГО ОБРАЗОВАНИЯ' in org_name.upper():
        return 'вуз'
    return None


# ОКВЭД общего и дошкольного образования (85.1x — ОКВЭД-2, 80.10/80.21 — старый ОКВЭД)
GENERAL_OKVED = re.compile(r'^(?:85\.1[1-4]|80\.10|80\.21)')
# детсад при ППМС-центре или ЦДО — всё равно детсад; частная школа часто с ОКВЭД доп. образования
KINDERGARTEN_NAME = re.compile(r'детск\w* сад|\b[А-ЯЁ]*ДОУ\b|д/с', re.IGNORECASE)
PRIVATE_SCHOOL = re.compile(r'частн\w* школ', re.IGNORECASE)
# юрлицо по ИНН — не школа и не детсад: колледж, доп. образование, оздоровительный лагерь, ППМС-центр
NOT_SCHOOL_ORG = re.compile(r'ПРОФЕССИОНАЛЬН|ДОПОЛНИТЕЛЬНОГО ОБРАЗОВАНИЯ(?<!ОБЩЕГО И ДОПОЛНИТЕЛЬНОГО ОБРАЗОВАНИЯ)'
                            r'|ОЗДОРОВИТЕЛЬНОЕ УЧРЕЖДЕНИЕ|ПСИХОЛОГО-ПЕДАГОГ|НУЖДАЮЩИХСЯ В ПСИХОЛОГО')
SCHOOL_ORG = re.compile(r'ОБЩЕОБРАЗОВАТ|ДОШКОЛЬН|ОБЩЕГО И ДОПОЛНИТЕЛЬНОГО')
# в файле ИНН органа управления образованием, а не самой школы
GOVERNMENT_ORG = re.compile(r'^(?:МИНИСТЕРСТВО|ДЕПАРТАМЕНТ|КОМИТЕТ|АДМИНИСТРАЦИЯ)|ОТДЕЛ ОБРАЗОВАНИЯ|УПРАВЛЕНИЕ ОБРАЗОВАНИ'
                            r'|ЦЕНТР ОБЕСПЕЧЕНИЯ|ЦЕНТРАЛИЗОВАННАЯ БУХГАЛТЕРИЯ')
GOVERNMENT_NAME = re.compile(r'\bУО\b|управлени\w* образован|отдел\w* образован', re.IGNORECASE)
# удалённые страницы ВК: владелец удалил сообщество или переименовал его в «Удалено»
DELETED_NAME = re.compile(r'\bdelet|удален[оа]?\b|удалить', re.IGNORECASE)
PLACEHOLDER = re.compile(r'^\s*(?:нет|не имеет|отсутству\w*|без \w+|-+|—)?\s*$|ученой степени нет|учёной степени нет', re.IGNORECASE)
DEGREE = re.compile(r'кандидат|доктор|^есть$', re.IGNORECASE)
TITLE = re.compile(r'доцент|профессор', re.IGNORECASE)


def Read(name):
    """Таблица по имени файла: ищем в orgs/, vk/, sites/info/, sites/people/"""
    for folder in (ORGS, VK, os.path.join(ROOT, 'data', 'sites', 'info'), os.path.join(ROOT, 'data', 'sites', 'people')):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return pd.read_csv(path, dtype=str, low_memory=False)
    raise FileNotFoundError(name)


def Filled(series):
    return series.notna() & ~series.fillna('').str.match(PLACEHOLDER)


def Ids(table, mask=None):
    return set(table.loc[mask if mask is not None else slice(None), 'id'])


# ---------- 1. список школ и детсадов ----------

def Orgs():
    """ИНН -> запись DaData (найденные по ИНН и по ФИО директора)"""
    dadata = Read('dadata.csv')
    dadata = dadata[dadata['search_status'] == 'ok']
    return dadata.drop_duplicates('inn').set_index('inn')


def ChooseInn(row, orgs):
    """ИНН паблика: найденный по ФИО (замена ликвидированного) > из файла > с госуслуг > с mskobr; действующий — в приоритете"""
    candidates = []
    for col in ('dadata_inn', 'inn', 'gosuslugi_inn', 'mskobr_inn'):
        if isinstance(row[col], str):
            candidates += [inn.strip() for inn in row[col].split(';') if inn.strip() not in candidates]
    if not candidates:
        return None
    active = [inn for inn in candidates if inn in orgs.index and orgs.at[inn, 'org_status'] == 'ACTIVE']
    return (active or candidates)[0]


def Institutions(orgs):
    ref = Read('reference_publics.csv')
    other = ref['institution_type'] == 'other'
    ref['final_inn'] = ref.apply(ChooseInn, axis=1, orgs=orgs)

    org = ref['final_inn'].map(lambda inn: orgs.loc[inn] if inn in orgs.index else None)
    okved = org.map(lambda o: o['main_okved_code'] if o is not None else None).fillna('')
    org_name = org.map(lambda o: o['org_full_name'] if o is not None else None).fillna('')
    name = ref['public_name'].fillna('')
    general_okved = okved.str.match(GENERAL_OKVED)
    general_name = name.str.contains(GENERAL)

    by_name = ((name.str.contains(NOT_SCHOOL) & ~(general_okved & general_name))
               | name.str.contains(STRICT_NOT_SCHOOL) | name.str.contains(PROFESSIONAL)) \
        & ~name.str.contains(KINDERGARTEN_NAME)
    # школа с ОКВЭД не общего образования (доп. образование, управление, соцзащита...) и без признаков школы в названиях
    by_okved = (ref['institution_type'] != 'kindergarten') & (okved != '') & ~general_okved \
        & ~general_name & ~org_name.str.contains(GENERAL) & ~name.str.contains(PRIVATE_SCHOOL)
    by_org = org_name.str.contains(NOT_SCHOOL_ORG) & ~org_name.str.contains(SCHOOL_ORG)
    government = org_name.str.contains(GOVERNMENT_ORG)
    by_org |= government & name.str.contains(GOVERNMENT_NAME)
    # школа с ИНН министерства или отдела образования — школу оставляем, ИНН убираем
    wrong_inn = government & ~by_org
    ref.loc[wrong_inn, 'final_inn'] = None
    print(f"Исключено по юрлицу из DaData: {by_org.sum()}; убран чужой ИНН (орган управления образованием): {wrong_inn.sum()}")
    deleted = name.str.contains(DELETED_NAME)
    excluded = by_name | by_okved | by_org | deleted
    print(f"Исключено не общеобразовательных: {(excluded & ~deleted).sum()} (по названию {by_name.sum()}, по ОКВЭД {(by_okved & ~by_name).sum()})")
    print(f"Исключено удалённых страниц ВК: {deleted.sum()}")

    kind = ref['id'].map(Read('public_kind.csv').set_index('id')['public_kind']).fillna('учреждение')
    irrelevant = (kind == 'нерелевантный') & ~excluded & ~other
    print(f"Исключено нерелевантных по ручной разметке: {irrelevant.sum()}")

    # в первом файле — все паблики; не школы и не детсады записаны как «другое»
    institution_type = ref['institution_type'].map(TYPE_NAMES)
    # Движение Первых, кружки, группы детсада, страницы педагогов — отдельный тип «объединение при школе/детсаде»
    attached = (kind != 'учреждение') & institution_type.notna()
    institution_type[attached] = institution_type[attached].map(
        lambda t: 'объединение при детсаде' if t == 'детсад' else 'объединение при школе')
    institution_type[other | excluded | irrelevant] = 'другое'
    # колледжи и вузы — отдельные типы; ручная метка «нерелевантный» важнее
    higher = pd.Series([HigherType(n, o, k) for n, o, k in zip(name, org_name, okved)], index=ref.index)
    higher[~(other | excluded) | irrelevant] = None
    institution_type[higher.notna()] = higher[higher.notna()]
    institution_type[deleted] = 'удалённая страница'
    out = pd.DataFrame({'id': ref['id'], 'public_name': ref['public_name'], 'institution_type': institution_type,
                        'inn': ref['final_inn'], 'site': ref['site']})
    out.to_csv(INSTITUTIONS_FILE, index=False)
    print(f"Сохранено {len(out)} пабликов в {INSTITUTIONS_FILE}")
    print(out['institution_type'].value_counts().to_string())
    print(f"С ИНН: {out['inn'].notna().sum()}, с сайтом: {out['site'].notna().sum()}")
    # файлы 2 и 3 — только по школам, детсадам и объединениям при них
    return out[out['institution_type'].isin(SCHOOL_TYPES)]


# ---------- объединения вместо отсутствующего учреждения ----------

# общие сайты, по которым школу не определить
SHARED_HOST = re.compile(r'(?:^|\.)(?:vk\.com|vk\.link|ok\.ru|t\.me|max\.ru|mail\.ru|yandex\.ru|google\.com|youtube\.com'
                         r'|будьвдвижении\.рф|xn--90acagbhgpca7c8c7f\.xn--p1ai|рддм\.рф|gov\.cap\.ru|edu\.ru)$')
INSTITUTION_TYPES = ['школа', 'детсад', 'школа_детсад']


def Host(site):
    host = site.fillna('').str.strip().str.lower().str.replace(r'^https?://', '', regex=True)
    return host.str.split('/').str[0].str.removeprefix('www.').str.rstrip('.')


# слова, которые не отличают одно учреждение от другого
NAME_STOP = re.compile(r'^(?:школ|средн|основн|начал|общео|образ|учреж|муниц|бюдже|казен|автон|госуд|детск|центр|движе|первы|точка|роста'
                       r'|медиа|пресс|навиг|библи|музей|школь|отдел|перви|имени|город|район|респу|облас|посел|сельс|корпу|филиа|групп'
                       r'|лицей|гимна|сад|официа|страни|новос|клуб|отряд|юнарм|совет|профс|органи|объед|спорт|студи|канал|журна)')
NUMBER_IN_NAME = re.compile(r'\d+')


def NameKey(name):
    """тип учреждения, номера и значимые основы слов из названия — чтобы найти школу объединения по названию"""
    name = name.lower().replace('ё', 'е')
    if re.search(r'детск\w* сад|доу\b|д/с|\bдс\b|детсад|ясли', name):
        kind = 'сад'
    else:
        kind = next((k for k in ('лице', 'гимназ', 'интернат', 'кадет') if k in name), 'школ')
    stems = {w[:5] for w in re.findall(r'[а-я]{4,}', name)} - {''}
    stems = {w for w in stems if not NAME_STOP.match(w)}
    return kind, frozenset(NUMBER_IN_NAME.findall(name)), stems


def NamedInstitutions(candidates, institutions, region):
    """для объединений — есть ли в том же регионе паблик учреждения того же типа с тем же номером и словом из названия"""
    by_stem = {}
    for idx, name in institutions.items():
        kind, numbers, stems = NameKey(name)
        for stem in stems:
            by_stem.setdefault(stem, []).append((idx, kind, numbers, stems))
    found = pd.Series(False, index=candidates.index)
    for idx, name in candidates.items():
        kind, numbers, stems = NameKey(name)
        for stem in stems:
            for other, other_kind, other_numbers, other_stems in by_stem.get(stem, []):
                same_region = region[idx] == region[other] or pd.isna(region[idx]) or pd.isna(region[other])
                same_school = numbers & other_numbers if numbers else not other_numbers and len(stems & other_stems) >= 2
                if same_region and kind == other_kind and same_school:
                    found[idx] = True
                    break
            if found[idx]:
                break
    return found


def WithStandIns(inst):
    """Для файлов 2 и 3: объединение, у учреждения которого нет своего паблика, записываем школой/детсадом.
    Учреждение узнаём по ИНН, по собственному сайту или по названию; на одно учреждение — одно объединение"""
    inst = inst.copy()
    host = Host(inst['site'])
    own = inst['institution_type'].isin(INSTITUTION_TYPES)
    # сайт общий, если он у пабликов нескольких разных юрлиц
    shared = host.groupby(host).transform(lambda h: inst.loc[h.index, 'inn'].nunique() >= 3)
    # в поле «сайт» бывает просто текст — берём только похожее на домен
    host = host.where(host.str.fullmatch(r'[\w-]+(?:\.[\w-]+)+') & ~host.str.contains(SHARED_HOST) & ~shared)

    attached = ~own & (inst['inn'].notna() | host.notna())
    covered = attached & (inst['inn'].isin(inst.loc[own, 'inn'].dropna()) | host.isin(host[own].dropna()))
    # «РДДМ | СОШ № 8, Инта» при паблике «МБОУ СОШ № 8, г. Инта» с другим сайтом
    region = inst['id'].map(Read('reference_publics.csv').set_index('id')['region'])
    names = inst['public_name'].fillna('')
    covered |= attached & NamedInstitutions(names[attached & ~covered], names[own], region)
    stand_in = attached & ~covered
    # несколько объединений одной школы — оставляем одно
    school_key = inst['inn'].fillna(host)
    stand_in &= ~school_key.where(stand_in).duplicated() | ~stand_in
    stand_in &= school_key.notna()
    # и по названию: два объединения одной школы с разными сайтами
    kept = []
    for idx in stand_in[stand_in].index:
        if kept and NamedInstitutions(names[[idx]], names[kept], region).iloc[0]:
            stand_in[idx] = False
        else:
            kept.append(idx)
    inst.loc[stand_in, 'institution_type'] = inst.loc[stand_in, 'institution_type'].map(
        {'объединение при школе': 'школа', 'объединение при детсаде': 'детсад'})
    print(f"Объединений вместо учреждения без своего паблика: {stand_in.sum()}")
    return inst


# ---------- 2. какие данные нашлись на сайтах ----------

def SummaryRows(inst, dated):
    school_info, kg_info = Read('school_info.csv'), Read('kindergarten_info.csv')
    sveden, mskobr, tatar = Read('sveden_school_info.csv'), Read('mskobr_school_info.csv'), Read('tatar_school_info.csv')
    school_people, kg_people = Read('school_people.csv'), Read('kindergarten_people.csv')
    sveden_people, mskobr_people, tatar_people = Read('sveden_people.csv'), Read('mskobr_people.csv'), Read('tatar_people.csv')

    def AnyCol(pairs):
        """объединение: паблики, у которых заполнена хоть одна из колонок (таблица, колонка[, маска])"""
        ids = set()
        for table, col, *mask in pairs:
            ids |= Ids(table, Filled(table[col]) & (mask[0] if mask else True))
        return ids

    def Flag(table, col):
        return table[col] == 'True'

    teachers = [(school_people, school_people['role_group'] == 'teacher'), (kg_people, kg_people['role_group'] == 'teacher'),
                (sveden_people, sveden_people['role'] == 'teacher'), (mskobr_people, mskobr_people['role_group'] == 'teacher'),
                (tatar_people, tatar_people['role_group'] == 'teacher')]
    people = {
        'subjects': [(school_people, 'subjects'), (kg_people, 'subjects'), (sveden_people, 'subjects'),
                     (mskobr_people, 'disciplines'), (tatar_people, 'subject')],
        'education': [(school_people, 'education_level'), (kg_people, 'education_level'), (sveden_people, 'education_level'),
                      (mskobr_people, 'education_level'), (tatar_people, 'education_level')],
        'specialty': [(school_people, 'specialty'), (kg_people, 'specialty'), (sveden_people, 'specialty'),
                      (mskobr_people, 'education'), (tatar_people, 'specialization')],
        'category': [(school_people, 'qualification_category'), (kg_people, 'qualification_category'),
                     (sveden_people, 'qualification'), (mskobr_people, 'attestation'), (tatar_people, 'qualification_category')],
        'experience': [(school_people, 'ped_experience_years'), (kg_people, 'ped_experience_years'),
                       (sveden_people, 'total_experience'), (mskobr_people, 'ped_experience_years'),
                       (tatar_people, 'ped_experience_years')],
        'courses': [(school_people, 'courses'), (kg_people, 'courses'), (sveden_people, 'courses'),
                    (mskobr_people, 'last_course_year'), (tatar_people, 'last_course_year')],
        'retraining': [(school_people, 'retraining'), (kg_people, 'retraining'), (tatar_people, 'retraining')],
        'awards': [(school_people, 'awards'), (kg_people, 'awards'), (mskobr_people, 'awards'), (tatar_people, 'awards')],
    }
    degree = set()
    for table, col in [(school_people, 'academic_degree'), (kg_people, 'academic_degree'), (sveden_people, 'degree'),
                       (mskobr_people, 'academic_degree'), (tatar_people, 'academic_degree')]:
        degree |= Ids(table, table[col].fillna('').str.contains(DEGREE))

    directors = (Ids(school_people, Flag(school_people, 'is_director') & school_people['full_name'].notna())
                 | Ids(kg_people, Flag(kg_people, 'is_head') & kg_people['full_name'].notna())
                 | AnyCol([(sveden, 'director'), (mskobr, 'director'), (tatar, 'director')]))
    # сайт открылся и что-то разобрали
    scraped = (Ids(school_info, school_info['scrape_status'].isin(['ok', 'partial']))
               | Ids(kg_info, kg_info['scrape_status'].isin(['ok', 'partial']))
               | Ids(sveden, sveden['scrape_status'].isin(['ok', 'discover_ok']) | Filled(sveden['director']))
               | Ids(mskobr, mskobr['scrape_status'] == 'ok') | Ids(tatar, tatar['scrape_status'] == 'ok'))
    mto = lambda *cols: lambda t: t[list(cols)].eq('True').any(axis=1)  # noqa: E731

    return [
        ('ИНН', set(inst.loc[inst['inn'].notna(), 'id'])),
        ('Сайт указан в паблике', set(inst.loc[inst['site'].notna(), 'id'])),
        ('Сайт открылся и данные получены', scraped),
        ('ФИО директора / заведующего', directors),
        ('Дата вступления директора в должность (DaData)', dated),
        ('Список педагогов', set().union(*[Ids(t, m) for t, m in teachers])),
        ('Предметы / должности педагогов', AnyCol(people['subjects'])),
        ('Уровень образования педагогов', AnyCol(people['education'])),
        ('Специальность / направление подготовки педагогов', AnyCol(people['specialty'])),
        ('Квалификационная категория педагогов', AnyCol(people['category'])),
        ('Стаж педагогов', AnyCol(people['experience'])),
        ('Повышение квалификации педагогов', AnyCol(people['courses'])),
        ('Профессиональная переподготовка педагогов', AnyCol(people['retraining'])),
        ('Награды педагогов', AnyCol(people['awards'])),
        ('Педагоги с учёной степенью (хотя бы один)', degree),
        ('Число учеников / воспитанников', AnyCol([(school_info, 'pupils'), (kg_info, 'pupils'), (sveden, 'pupils'),
                                                   (mskobr, 'n_pupils'), (tatar, 'n_pupils')])),
        ('Число выпускников 11 класса', AnyCol([(school_info, 'grads_11')])),
        ('Число выпускников 9 класса', AnyCol([(school_info, 'grads_9')])),
        ('Доля поступивших в вузы', AnyCol([(school_info, 'university_pct')])),
        ('Средний балл ЕГЭ', AnyCol([(school_info, 'ege_avg')])),
        ('Стобалльники ЕГЭ (упоминание)', Ids(mskobr, Flag(mskobr, 'ege_100_mentioned')) | Ids(tatar, Flag(tatar, 'ege_100_mentioned'))),
        ('Достижения (текст)', AnyCol([(school_info, 'achievements_raw')])),
        ('Материально-техническое обеспечение (текст)', AnyCol([(school_info, 'mto_raw'), (kg_info, 'mto_text_length')])
         | Ids(sveden, sveden['has_library'].notna()) | Ids(tatar, Flag(tatar, 'has_mto_page'))),
        ('Число компьютеров', AnyCol([(school_info, 'mto_computers'), (mskobr, 'mto_computers'), (tatar, 'mto_computers')])),
        ('Число учебных кабинетов', AnyCol([(school_info, 'mto_rooms'), (mskobr, 'mto_cabinets'), (tatar, 'mto_classrooms')])),
        ('Число мест (проектная мощность)', AnyCol([(school_info, 'mto_seats')])),
        ('Спортзал', Ids(kg_info, mto('has_sport_hall')(kg_info)) | Ids(sveden, mto('has_sport')(sveden))
         | Ids(tatar, mto('has_sport_hall')(tatar))),
        ('Библиотека', Ids(sveden, mto('has_library')(sveden)) | Ids(tatar, mto('has_library')(tatar))
         | AnyCol([(mskobr, 'mto_library_books')])),
        ('Бассейн', Ids(kg_info, mto('has_pool')(kg_info)) | Ids(tatar, mto('has_pool')(tatar))),
        ('Медкабинет', Ids(kg_info, mto('has_medical_room')(kg_info)) | Ids(tatar, mto('has_medical_room')(tatar))),
        ('Музыкальный зал', Ids(kg_info, mto('has_music_hall')(kg_info))),
        ('Логопед', Ids(kg_info, mto('has_speech_therapist')(kg_info))),
        ('Психолог', Ids(kg_info, mto('has_psychologist')(kg_info))),
        ('Сенсорная комната', Ids(kg_info, mto('has_sensory_room')(kg_info))),
        ('Число групп детсада', AnyCol([(kg_info, 'kg_groups')])),
    ]


def Summary(inst, directors):
    # школа_детсад считаем вместе со школами
    # объединения при школах и детсадах не считаем — их данные с того же сайта, что у самого учреждения
    schools = set(inst.loc[inst['institution_type'].isin(['школа', 'школа_детсад']), 'id'])
    kindergartens = set(inst.loc[inst['institution_type'] == 'детсад', 'id'])
    rows = [('Всего в списке', len(schools), len(kindergartens))]
    rows += [(label, len(ids & schools), len(ids & kindergartens)) for label, ids in SummaryRows(inst, set(directors['id']))]
    out = pd.DataFrame(rows, columns=['данные', 'школы (вместе со школа_детсад)', 'детсады'])
    out.to_csv(SUMMARY_FILE, index=False)
    print(f"Сохранено в {SUMMARY_FILE}:\n{out.to_string(index=False)}")


# ---------- 3. даты вступления директоров в должность ----------

def Fio(name):
    """ФИО без учёта порядка слов и приписок в скобках: «Иванова Анна Петровна» = «Анна Петровна Иванова»"""
    name = name.fillna('').str.lower().str.replace('ё', 'е').str.replace(r'\(.*?\)', ' ', regex=True)
    return name.str.findall(r'[а-яa-z-]+').map(lambda words: ' '.join(sorted(words[:3])))


def DirectorLinks():
    """(id паблика, ФИО) -> страница руководителя на сайте: профиль на госуслугах или раздел «Руководство» в «Сведениях»"""
    links = []
    for name, flag in [('school_people', 'is_director'), ('kindergarten_people', 'is_head')]:
        people = Read(f'{name}.csv').merge(Read(f'{name}_links.csv')[['person_id', 'profile_url']], on='person_id')
        links.append(people.loc[people[flag] == 'True', ['id', 'full_name', 'profile_url']]
                     .set_axis(['id', 'fio', 'url'], axis=1))
    # «Сведения» со стандартным адресом /sveden/managers; у второго прохода адрес страницы не сохранён
    sveden = Read('sveden_people.csv')
    sveden = sveden[sveden['role'] == 'director'].merge(Read('sveden_school_info.csv')[['id', 'scrape_status']], on='id')
    bases = get_sveden.Targets()[['id', 'base']].astype(str).drop_duplicates('id')
    sveden = sveden[sveden['scrape_status'] == 'ok'].merge(bases, on='id')
    links.append(pd.DataFrame({'id': sveden['id'], 'fio': sveden['fio'], 'url': sveden['base'] + '/sveden/managers'}))
    links = pd.concat(links).dropna(subset=['url'])
    links['fio'] = Fio(links['fio'])
    return links.drop_duplicates(['id', 'fio']).set_index(['id', 'fio'])['url']


def DirectorDates(inst, orgs):
    org = orgs.reindex(inst['inn'])
    out = pd.DataFrame({'id': inst['id'].values, 'public_name': inst['public_name'].values,
                        'institution_type': inst['institution_type'].values, 'inn': inst['inn'].values,
                        'director': org['director'].values, 'director_since': org['director_since'].values,
                        'org_status': org['org_status'].values})
    # у ликвидированных юрлиц директор уже не актуален
    # у объединений (Движение Первых, кружки...) своего директора нет — только у самих школ и детсадов
    out = out[out['director_since'].notna() & out['director'].notna() & (out['org_status'] == 'ACTIVE')
              & out['institution_type'].isin(INSTITUTION_TYPES)]
    out = out.drop(columns='org_status')
    # ссылка — только если на сайте тот же человек, что в ЕГРЮЛ
    links = DirectorLinks()
    key = pd.MultiIndex.from_arrays([out['id'], Fio(out['director'])])
    out['director_url'] = links.reindex(key).values
    print(f"Со ссылкой на страницу директора: {out['director_url'].notna().sum()}")
    out.to_csv(DIRECTORS_FILE, index=False)
    print(f"Сохранено {len(out)} директоров с датой в {DIRECTORS_FILE}")
    print(out['institution_type'].value_counts().to_string())
    return out


def DirectorYears(directors):
    """Сколько директоров вступило в должность в каждом году; одно юрлицо (ИНН) считаем один раз, даже если у него несколько пабликов"""
    orgs = directors.drop_duplicates('inn').copy()
    orgs['год'] = orgs['director_since'].str[:4].astype(int)
    orgs['kind'] = orgs['institution_type'].replace({'школа_детсад': 'школа'})
    out = pd.crosstab(orgs['год'], orgs['kind']).reindex(columns=['школа', 'детсад'], fill_value=0)
    out.columns = ['школы (вместе со школа_детсад)', 'детсады']
    out.loc['Всего'] = out.sum()
    out.to_csv(DIRECTOR_YEARS_FILE)
    print(f"Сохранено в {DIRECTOR_YEARS_FILE}:\n{out.to_string()}")


if __name__ == '__main__':
    orgs = Orgs()
    inst = WithStandIns(Institutions(orgs))
    directors = DirectorDates(inst, orgs)
    Summary(inst, directors)
    DirectorYears(directors)
