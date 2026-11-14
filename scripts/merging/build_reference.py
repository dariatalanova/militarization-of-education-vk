import os
import json
import re
import sys
import time
import pandas as pd
from dotenv import load_dotenv

# функции сбора и разбора пабликов из ВК
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scraping-vk'))
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
load_dotenv(os.path.join(ROOT, '.env'))
import get_sites  # noqa: E402

SITES_FILE = os.path.join(ROOT, 'data', 'vk', 'groups_sites.csv')
ORGS_SITES_FILE = os.path.join(ROOT, 'data', 'orgs', 'orgs_sites.csv')
DADATA_FILE = os.path.join(ROOT, 'data', 'orgs', 'dadata.csv')
GOSWEB_INN_FILE = os.path.join(ROOT, 'data', 'sites', 'raw', 'gosweb_inn_raw.jsonl')
GOSWEB_KG_FILE = os.path.join(ROOT, 'data', 'sites', 'raw', 'gosweb_kg_raw.jsonl')
MSKOBR_FILE = os.path.join(ROOT, 'data', 'sites', 'raw', 'mskobr_raw.jsonl')
OUTPUT_FILE = os.path.join(ROOT, 'data', 'orgs', 'reference_publics.csv')

SITE_COLUMNS = ['site', 'site_host', 'site_type']
# тип по адресу сайта на госуслугах — когда название паблика ничего не говорит
SITE_KINDERGARTEN = re.compile(r'^(?:ds|dou|mdou|madou|mbdou|detsad|detskijsad)[\d-]|^d\d{5,}\.', re.IGNORECASE)
SITE_SCHOOL = re.compile(r'^(?:sh|shkola|school|sch|gimn|licej|liczej|lyceum|sosh|oosh)|^co[\d-]', re.IGNORECASE)
# школы без ИНН с занятием в названии (языки, танцы, спорт, кулинария...) — не общеобразовательные
NOT_GENERAL = re.compile(
    r'язык|английск|англ\.|english|китайск|немецк|французск|испанск|итальянск|греческ|японск|корейск|лингв|полиглот'
    r'|танц|хореограф|балет|вокал|музык|хор(?:ов|\b)|рисован|живопис|искусств|художеств|арт-?студи|гончарн|керамик|скульпт'
    r'|спорт|плаван|борьб|карат[эе]|дзюдо|самбо|тхэквондо|\bбокс|тайск\w* бокс|джиу|айкидо|\bушу\b|кикбокс|шахмат|фигурн|гимнастик|\bйог|фитнес'
    r'|скалолаз|туризм|верхов\w* езд|конн\w* спорт|конный|кайт|серф|сап-|каяк|бег[ау]?\b|лыж|футбол|хоккей|волейбол|баскетбол|теннис|бадминтон|капоэйр'
    r'|автошкол|вожден|мотокросс|\bмото\b|программир|\bIT\b|\bИТ\b|айти|робот|алгоритмик|компьютер|блогер|журналист|\bкино|телевид|театр|актер|актёр'
    r'|модел|красот|бьюти|маникюр|педикюр|макияж|визаж|парикмах|\bброви|ресниц|кулинар|кондитер|флорист|шить|шитья|рукодел|столяр|ремес'
    r'|психолог|гипноз|трейдинг|бизнес|менеджмент|маркетинг|финанс|инвест|высш\w* школ|ментальн|скорочтен|раннего развит|развития реб'
    r'|дошколят|малыш(?:ей|ам|к|и\b)|подготовк|репетитор|ЕГЭ|ОГЭ|сомелье|фотограф|олимпийск\w* резерв|массаж|остео|эзотер|астролог|\bтаро\b|руны'
    r'|онлайн|online|для взрослых|юных|юного|вожат|пилот|парашют|дайвинг|водолаз|охран|безопасност\w* школ|материалы для урока'
    r'|фехтов|этикет|эстетик|школ\w* речи|речь|груминг|кератин|беремен|бубн|бубен|бортпровод|колорист|бильярд|мозаик|кардиолог|школ\w* движени|магии|маги[яи]\b'
    r'|школ\w* слова|косметолог|кружев|перевод|предназначен|нумеролог|триатл|телесн|рейки|\bНЛП\b|гейш|брейк|стил[яь]|портрет|урбанист|\bКВН\b'
    r'|фельдшер|творчеств|досуг|кукол|лидер|\bЖКХ\b|спецназ|тела\b|школ\w* развития|развития интеллект|навык|парусн|лицензированн|частной практик'
    r'|учебник|\bPSD\b|нооcфер|заочн|экологическ|сколково|тьютор|медиашкол|фото|арт[\s-]|дизайн',
    re.IGNORECASE)
# явные признаки общеобразовательной школы — перевешивают NOT_GENERAL
GENERAL = re.compile(
    r'[СОН]?ОШ\b|СОШ|ООШ|НОШ|\bСШ\b|гимнази|лице[йя]|общеобразоват|средн\w* школ|основн\w* школ|кадетск|центр образования'
    r'|\b[А-ЯЁ]*(?<!Д)ОУ\b|\bМО[АБК]У\b|\bМОБУ|интернат|№|N\s?\d|\d+\s*-?\s*я?\s*школ|школ\w*\s*№?\s*\d', re.IGNORECASE)
# сайты, адрес которых свой у каждой школы — по ним ищем дубли пабликов
SCHOOL_OWN_SITE = re.compile(r'gosuslugi\.ru$|\.mskobr\.ru$')


def FetchNames(ids):
    """Название паблика из ВК для тех, кого нет в groups_sites.csv"""
    tokens = get_sites.CheckTokens()
    rows = []
    for i in range(0, len(ids), get_sites.BATCH_SIZE):
        tokens.append(tokens.pop(0))
        groups = get_sites.FetchBatch(tokens, ",".join(map(str, ids[i:i + get_sites.BATCH_SIZE])))
        rows += [{'id': g['id'], 'public_name': g.get('name')} for g in groups or []]
        time.sleep(get_sites.THROTTLE)
    return pd.DataFrame(rows, columns=['id', 'public_name'])


def ReadJsonl(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding='utf-8') as file:
        for line in file:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # недописанная строка — сбор ещё идёт
                continue
    return rows


def InnValid(inn):
    """Контрольные цифры ИНН (10 цифр — организация, 12 — ИП/физлицо)"""
    digits = [int(c) for c in inn]
    check = lambda weights: sum(w * d for w, d in zip(weights, digits)) % 11 % 10
    if len(digits) == 10:
        return check([2, 4, 10, 3, 5, 9, 4, 6, 8]) == digits[9]
    if len(digits) == 12:
        return check([7, 2, 4, 10, 3, 5, 9, 4, 6, 8]) == digits[10] and \
            check([3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8]) == digits[11]
    return False


def CleanInn(inn):
    """ИНН с сайта: школы иногда склеивают ИНН с КПП или опечатываются — берём только корректный"""
    inn = re.sub(r'\D', '', inn or '')
    return next((c for c in (inn, inn[:10], inn[:12]) if c and InnValid(c)), None)


def GosuslugiInns():
    """Сайт на госуслугах -> ИНН из блока реквизитов (собирает get_gosweb.py --inn и --kindergartens).
    ИНН, найденный просто в тексте страницы, не берём — там бывает ИНН учредителя"""
    rows = ReadJsonl(GOSWEB_KG_FILE) + ReadJsonl(GOSWEB_INN_FILE)  # при повторе хоста берём более поздний сбор ИНН
    inns = {r['host']: CleanInn(r.get('inn')) for r in rows if r.get('requisites_source') == 'table'}
    return {host: inn for host, inn in inns.items() if inn}


def MskobrInns():
    """Сайт московской школы -> ИНН из карточки школы в реестре (собирает get_mskobr.py)"""
    inns = {}
    for r in ReadJsonl(MSKOBR_FILE):
        inn = (((r.get('organization') or {}).get('data')) or {}).get('inn')
        if inn:
            inns[r['host']] = str(inn)
    return inns


def DadataInns():
    """id паблика -> ИНН школы, найденной в DaData по ФИО директора (нет ИНН или все ИНН ликвидированы)"""
    if not os.path.exists(DADATA_FILE):
        return {}
    dadata = pd.read_csv(DADATA_FILE, dtype={'inn': 'string'})
    found = dadata[(dadata['search_by'] == 'fio') & (dadata['search_status'] == 'ok')]
    return found.drop_duplicates('id').set_index('id')['inn'].to_dict()


# ---------- регион ----------

GOSWEB_CODE = re.compile(r'-r(\d+)\.gosweb\.gosuslugi\.ru$')
POSTCODE = re.compile(r'(?<!\d)(\d{3})\d{3}(?!\d)')
REGION_SYNONYMS = {'Чувашская Республика - Чувашия': 'Чувашская Республика'}
# регионы, которых нет в файле с ИНН
EXTRA_REGIONS = ['город Севастополь', 'Донецкая Народная Республика', 'Луганская Народная Республика',
                 'Запорожская область', 'Херсонская область']
# название региона в адресе: «Курская обл.», «Респ. Татарстан», «Татарстан Респ», «г. Москва»
REGION_WORDS = {
    'Республика Северная Осетия - Алания': r'Осети|Алани', 'Республика Марий Эл': r'Марий\s+Эл',
    'Республика Саха (Якутия)': r'Саха\b|Якути', 'Ханты-Мансийский автономный округ - Югра': r'Ханты-Мансийск\w*\s+(?:автономн|АО)|Югр',
    'Ямало-Ненецкий автономный округ': r'Ямало-Ненецк|ЯНАО', 'Ненецкий автономный округ': r'(?<!Ямало-)Ненецк\w*\s+(?:автономн|АО)',
    'Чукотский автономный округ': r'Чукотск\w*\s+(?:автономн|АО)', 'Еврейская автономная область': r'Еврейск\w*\s+(?:автономн|АО)',
    'Кабардино-Балкарская Республика': r'Кабардино', 'Карачаево-Черкесская Республика': r'Карачаево',
    'Удмуртская Республика': r'Удмурт', 'Чеченская Республика': r'Чеченск|Чечн', 'Чувашская Республика': r'Чуваш',
    'Донецкая Народная Республика': r'Донецк\w*\s+Народн|\bДНР\b', 'Луганская Народная Республика': r'Луганск\w*\s+Народн|\bЛНР\b',
    'город Москва': r'(?:\bг\.?|\bгород)\s*Москва\b|\bМосква\s*г\b', 'город Санкт-Петербург': r'Санкт-Петербург',
    'город Севастополь': r'Севастопол',
}


def RegionPattern(region):
    """«Курская область» -> «Курск… обл/край», «Республика Коми» -> «Коми»"""
    if region in REGION_WORDS:
        return REGION_WORDS[region]
    words = region.split()
    if words[0] == 'Республика':
        return r'\b' + re.escape(' '.join(words[1:])) + r'\b'
    return r'\b' + re.escape(words[0][:-2]) + r'\w*\.?\s+(?:обл|кр\b|кр\.|край|автономн)'


def LearnMap(keys, regions, min_share=0.95, min_count=3):
    """Ключ (код сайта, индекс) -> регион, если почти всегда один и тот же"""
    pairs = pd.DataFrame({'key': keys, 'region': regions}).dropna()
    stats = pairs.groupby('key')['region'].agg(lambda x: (x.value_counts().index[0], x.value_counts().iloc[0], len(x)))
    return {k: r for k, (r, top, n) in stats.items() if n >= min_count and top / n >= min_share}


def Addresses():
    """Сайт -> адрес: реквизиты школ на госуслугах, сведения детсадов"""
    addresses = {r['host']: r.get('address') for r in ReadJsonl(GOSWEB_KG_FILE) if r.get('address')}
    for r in ReadJsonl(GOSWEB_INN_FILE):
        address = (r.get('requisites') or {}).get('Юридический адрес')
        if address:
            addresses[r['host']] = address
    return addresses


def Regions(ref, orgs):
    """Регион: из файла с ИНН; иначе московский сайт; код региона в адресе сайта госуслуг;
    почтовый индекс в адресе; название региона в адресе"""
    orgs = orgs.dropna(subset=['region']).assign(region=lambda d: d['region'].replace(REGION_SYNONYMS))
    region = ref['id'].map(orgs.drop_duplicates('id').set_index('id')['region'])
    region = region.mask(region.isna() & ref['site_host'].fillna('').str.endswith('.mskobr.ru'), 'город Москва')

    code = ref['site_host'].fillna('').str.extract(GOSWEB_CODE)[0]
    region = region.fillna(code.map(LearnMap(orgs['site_host'].fillna('').str.extract(GOSWEB_CODE)[0], orgs['region'])))

    address = ref['site_host'].map(Addresses())
    postcode = address.fillna('').str.extract(POSTCODE)[0]
    region = region.fillna(postcode.map(LearnMap(orgs['address'].fillna('').str.extract(POSTCODE)[0], orgs['region'])))

    patterns = {r: re.compile(RegionPattern(r), re.I) for r in sorted(set(orgs['region']) | set(EXTRA_REGIONS))}
    by_name = address.map(lambda a: next((r for r, p in patterns.items() if p.search(a)), None) if isinstance(a, str) else None)
    return region.fillna(by_name)


def BuildReference():
    mine = pd.read_csv(SITES_FILE, low_memory=False, usecols=['owner_id', 'public_name', 'institution_type'] + SITE_COLUMNS)
    mine['id'] = mine['owner_id'].abs()

    orgs_all = pd.read_csv(ORGS_SITES_FILE, low_memory=False, dtype={'inn': 'string'})
    # одна группа может быть привязана к нескольким юрлицам — склеиваем ИНН
    inns = orgs_all.groupby('id')['inn'].agg(lambda x: '; '.join(x.dropna().unique()) or None)
    orgs = orgs_all.drop_duplicates('id')[['id'] + SITE_COLUMNS]

    # паблик есть в обеих базах — берём строку из файла с ИНН; название и тип — из моей выборки или из ВК
    names = mine.set_index('id')[['public_name', 'institution_type']]
    missing = orgs.loc[~orgs['id'].isin(names.index), 'id'].tolist()
    fetched = FetchNames(missing).set_index('id')
    fetched['institution_type'] = fetched['public_name'].map(get_sites.ClassifyInstitution)
    orgs = orgs.join(pd.concat([names, fetched]), on='id')

    ref = pd.concat([orgs, mine.loc[~mine['id'].isin(orgs['id']), orgs.columns]], ignore_index=True)
    ref['inn'] = ref['id'].map(inns)

    # в файле с ИНН только школы: школа-детсад, если название на это указывает, иначе школа
    has_inn = ref['inn'].notna()
    ref.loc[has_inn, 'institution_type'] = ref.loc[has_inn, 'institution_type'].map(
        lambda t: 'school_kindergarten' if t in ('school_kindergarten', 'kindergarten') else 'school')
    # школа без ИНН, но в названии занятие (школа английского, плавания...) — other
    name = ref['public_name'].fillna('')
    not_general = (~has_inn & ref['institution_type'].isin(['school', 'school_kindergarten'])
                   & name.str.contains(NOT_GENERAL) & ~name.str.contains(GENERAL))
    ref.loc[not_general, 'institution_type'] = 'other'
    print(f"Школы без ИНН с занятием в названии -> other: {not_general.sum()}")
    # «other» без ИНН — тип по адресу сайта на госуслугах
    gos_host = ref['site_host'].where(ref['site_type'] == 'gosuslugi').fillna('')
    other = ref['institution_type'] == 'other'
    ref.loc[other & gos_host.str.match(SITE_KINDERGARTEN), 'institution_type'] = 'kindergarten'
    ref.loc[other & gos_host.str.match(SITE_SCHOOL), 'institution_type'] = 'school'

    # один сайт школы у нескольких пабликов: если у кого-то из них есть ИНН — паблики без ИНН удаляем
    own_site = ref['site_host'].where(ref['site_host'].fillna('').str.contains(SCHOOL_OWN_SITE))
    has_inn_on_site = ref['inn'].notna().groupby(own_site).transform('any').fillna(False).astype(bool)
    dropped = ref[has_inn_on_site & ref['inn'].isna()]
    ref = ref.drop(dropped.index)
    print(f"Удалено дублей по сайту (без ИНН при наличии паблика с ИНН): {len(dropped)}")

    # ИНН из других источников — отдельными колонками
    ref['gosuslugi_inn'] = ref['site_host'].map(GosuslugiInns())
    ref['dadata_inn'] = ref['id'].map(DadataInns())
    ref['mskobr_inn'] = ref['site_host'].map(MskobrInns())
    ref['region'] = Regions(ref, orgs_all)

    ref = ref[['id', 'public_name', 'institution_type', 'region'] + SITE_COLUMNS +
              ['inn', 'gosuslugi_inn', 'dadata_inn', 'mskobr_inn']].sort_values('id')
    ref.to_csv(OUTPUT_FILE, index=False)

    print(f"Сохранено {len(ref)} пабликов в {OUTPUT_FILE}")
    print(ref['institution_type'].value_counts(dropna=False).to_string())
    print(f"С регионом: {ref['region'].notna().sum()}")
    for col in ['inn', 'gosuslugi_inn', 'dadata_inn', 'mskobr_inn']:
        differs = ref[col].notna() & ref['inn'].notna() & (ref[col] != ref['inn']) if col != 'inn' else None
        print(f"{col}: {ref[col].notna().sum()}" + (f", отличается от inn: {differs.sum()}" if col != 'inn' else ''))


if __name__ == '__main__':
    BuildReference()
