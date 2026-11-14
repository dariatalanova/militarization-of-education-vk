import os
import re
import sys
import json
import time
import logging
import datetime
import requests
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
load_dotenv(os.path.join(ROOT, '.env'))

# классификатор названий школ и запросы к ВК из сбора пабликов
sys.path.append(os.path.join(ROOT, 'scripts', 'scraping-vk'))
import get_sites  # noqa: E402

sys.path.append(os.path.join(ROOT, 'scripts', 'merging'))
import build_reference  # noqa: E402

DATA_DIR = os.path.join(ROOT, 'data')
ORGS_FILE = os.path.join(DATA_DIR, 'orgs', 'orgs_sites.csv')
SITES_FILE = os.path.join(DATA_DIR, 'vk', 'groups_sites.csv')
PUBLICS_FILE = os.path.join(DATA_DIR, 'orgs', 'reference_publics.csv')
# директора с сайтов школ и детсадов: файл -> (колонка ФИО, колонка «руководитель»)
PEOPLE_FILES = {os.path.join(DATA_DIR, 'sites', 'people', f): cols for f, cols in {
    'school_people.csv': ('full_name', 'is_director'),          # госуслуги, школы
    'kindergarten_people.csv': ('full_name', 'is_head'),        # госуслуги, детсады
    'mskobr_people.csv': ('full_name', 'is_director'),          # Москва
    'tatar_people.csv': ('full_name', 'is_director'),           # Татарстан
    'sveden_people.csv': ('fio', 'is_head'),                    # обычные сайты, раздел /sveden/
}.items()}
RAW_FILE = os.path.join(DATA_DIR, 'orgs', 'dadata_raw.jsonl')
OUTPUT_FILE = os.path.join(DATA_DIR, 'orgs', 'dadata.csv')
LOG_FILE = os.path.join(DATA_DIR, 'logs', 'orgs_errors.log')

TOKEN = os.getenv('DADATA_TOKEN')
API_URL = 'https://suggestions.dadata.ru/suggestions/api/4_1/rs'

DELAY = 0.1  # лимит DaData — 30 запросов в секунду
REQUEST_TIMEOUT = 30
RETRY_LIMIT = 3
LIMIT_RETRY = 3600  # проверка суточного лимита раз в час, сек

SCHOOL_TYPES = ['school', 'school_kindergarten']
INSTITUTION_TYPES = SCHOOL_TYPES + ['kindergarten']
# актуальный ИНН с сайта школы — колонка опорного файла -> источник
SITE_INN_COLUMNS = {'gosuslugi_inn': 'gosuslugi', 'mskobr_inn': 'mskobr'}
# ОКВЭД общего образования: 85.12 начальное, 85.13 основное, 85.14 среднее; 85.11 — дошкольное
SCHOOL_OKVED = re.compile(r'^85\.1[234]')
OKVED = {
    'school': ['85.12', '85.13', '85.14'],
    'school_kindergarten': ['85.11', '85.12', '85.13', '85.14'],
    'kindergarten': ['85.11'],
}
# служебные слова в названии региона — по остальным сравниваем регион паблика и адрес организации
REGION_STOPWORDS = {'область', 'край', 'республика', 'респ', 'город', 'автономный', 'автономная', 'округ', 'обл', 'югра',
                    'кузбасс', 'чувашия', 'якутия', 'алания', 'севастополь'}

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%H:%M:%S',
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE, encoding='utf-8')],
)
log = logging.getLogger(__name__)


class DailyLimitError(Exception):
    """Исчерпан суточный лимит DaData (10 000 запросов на бесплатном тарифе)"""


# ---------- DaData ----------

def Call(method, payload):
    for attempt in range(1, RETRY_LIMIT + 1):
        time.sleep(DELAY)
        try:
            response = requests.post(f'{API_URL}/{method}', json=payload, timeout=REQUEST_TIMEOUT, headers={
                'Authorization': f'Token {TOKEN}', 'Content-Type': 'application/json', 'Accept': 'application/json'})
        except requests.exceptions.RequestException as e:
            log.warning(f"Ошибка запроса {method}: {type(e).__name__}. Повтор {attempt}/{RETRY_LIMIT}")
            time.sleep(10 * attempt)
            continue
        if response.status_code == 200:
            return response.json().get('suggestions', [])
        if response.status_code == 403:
            raise DailyLimitError(response.text[:200])
        log.warning(f"DaData {method}: {response.status_code} {response.text[:200]}. Повтор {attempt}/{RETRY_LIMIT}")
        time.sleep(5 * attempt)
    return None


def Date(ms):
    return datetime.datetime.fromtimestamp(ms / 1000, datetime.UTC).strftime('%Y-%m-%d') if ms else None


def Org(suggestion):
    """Нужные поля из ответа DaData"""
    data = suggestion['data']
    management = data.get('management') or {}
    state = data.get('state') or {}
    address = data.get('address') or {}
    return {
        'inn': data.get('inn'),
        'ogrn': data.get('ogrn'),
        'org_name': suggestion.get('value'),
        'org_full_name': (data.get('name') or {}).get('full_with_opf'),
        'org_status': state.get('status'),
        'liquidation_date': Date(state.get('liquidation_date')),
        'director': management.get('name'),
        'director_position': management.get('post'),
        'director_since': Date(management.get('start_date')),
        'reg_date': Date(state.get('registration_date')),
        'legal_address': address.get('unrestricted_value') or address.get('value'),
        'main_okved_code': data.get('okved'),
    }


def ByInn(inn):
    found = Call('findById/party', {'query': inn, 'branch_type': 'MAIN'})
    if found is None:
        return {'status': 'error'}
    return {'status': 'ok', **Org(found[0])} if found else {'status': 'not_found'}


def Norm(name):
    return re.sub(r'\s+', ' ', (name or '').lower().replace('ё', 'е')).strip()


def IsTarget(suggestion, institution_type):
    """Организация того же типа, что и паблик: по ОКВЭД или по названию"""
    okved = suggestion['data'].get('okved') or ''
    kind = get_sites.ClassifyInstitution(suggestion.get('value'))
    if institution_type == 'kindergarten':
        return okved.startswith('85.11') or kind in ('kindergarten', 'school_kindergarten')
    return bool(SCHOOL_OKVED.match(okved)) or kind in SCHOOL_TYPES


def InRegion(suggestion, region):
    """Адрес организации в регионе паблика (регион неизвестен — не проверяем)"""
    if not isinstance(region, str) or not region:
        return True
    words = [w[:5] for w in re.findall(r'[а-яё]+', Norm(region)) if w not in REGION_STOPWORDS and len(w) > 3]
    org_region = Norm((((suggestion['data'].get('address') or {}).get('data')) or {}).get('region_with_type'))
    return not words or not org_region or any(w in org_region for w in words)


def Similarity(public_name, suggestion):
    """Доля общих слов и номеров у названия паблика и организации"""
    words = lambda s: set(re.findall(r'[а-яёa-z]{3,}|\d+', Norm(s)))
    a, b = words(public_name), words(suggestion.get('value')) | words((suggestion['data'].get('name') or {}).get('full'))
    return len(a & b) / len(a) if a else 0


# общие слова названий, по которым нельзя узнать конкретное учреждение
GENERIC_WORDS = {'школа', 'детский', 'детского', 'сад', 'сада', 'садик', 'дошкольное', 'дошкольного', 'образовательное',
                 'образовательная', 'образовательный', 'учреждение', 'муниципальное', 'муниципальный', 'бюджетное',
                 'автономное', 'казенное', 'государственное', 'общеобразовательная', 'общеобразовательное', 'средняя',
                 'основная', 'начальная', 'центр', 'развития', 'ребенка', 'комбинированного', 'общеразвивающего', 'вида',
                 'имени', 'города', 'район', 'района', 'область', 'области', 'края', 'республики', 'филиал', 'структурное',
                 'подразделение', 'частный', 'частное', 'официальная', 'страница', 'группа', 'села', 'поселка'}
NUMBER = re.compile(r'(?<!\d)\d{1,4}(?!\d)')


def FioMatch(public_name, region, org):
    """Проверка организации, найденной по ФИО (директора бывают полными тёзками):
    mismatch — другой регион или другой номер в названии; match — общий номер или значимое слово названия
    (по основе из 5 букв: «Константиновский» = «Константиновская»); weak — общих примет нет"""
    address = Norm(org.get('legal_address'))
    if isinstance(region, str) and address:
        words = [w[:5] for w in re.findall(r'[а-яё]+', Norm(region)) if w not in REGION_STOPWORDS and len(w) > 3]
        if words and not any(w in address for w in words):
            return 'mismatch'
    org_name = f"{org.get('org_name') or ''} {org.get('org_full_name') or ''}"
    nums_pub, nums_org = set(NUMBER.findall(public_name or '')), set(NUMBER.findall(org_name))
    if nums_pub and nums_org and not nums_pub & nums_org:
        return 'mismatch'
    stems = lambda text: {w[:5] for w in re.findall(r'[а-яёa-z]{4,}', Norm(text)) if w not in GENERIC_WORDS}
    if nums_pub & nums_org or stems(public_name) & (stems(org_name) | stems(address)):
        return 'match'
    return 'weak'


def ByDirector(fio, public_name=None, institution_type='school', region=None):
    """Школа или детсад, где этот человек — руководитель, в регионе паблика. Сначала ищем по ОКВЭД типа
    учреждения, затем среди всех организаций. Кандидаты с другим регионом или номером отбрасываются;
    из нескольких — с названием, больше похожим на паблик, затем действующие.
    ok — только если у названий есть общие приметы (FioMatch) и кандидат один или явно лучше остальных"""
    found = []
    for okved in ({'okved': OKVED[institution_type]}, {}):
        found = Call('suggest/party', {'query': fio, 'count': 20, 'type': 'LEGAL', **okved})
        if found is None:
            return {'status': 'error'}
        led = [s for s in found if Norm((s['data'].get('management') or {}).get('name')) == Norm(fio)]
        schools = [s for s in led if IsTarget(s, institution_type) and InRegion(s, region)
                   and FioMatch(public_name, region, Org(s)) != 'mismatch']
        if schools:
            break
    if not schools:
        return {'status': 'not_found', 'n_candidates': len(led)}
    schools.sort(key=lambda s: (FioMatch(public_name, region, Org(s)) != 'match', -Similarity(public_name, s),
                                (s['data'].get('state') or {}).get('status') != 'ACTIVE',
                                not SCHOOL_OKVED.match(s['data'].get('okved') or '')))
    # несколько кандидатов, но название паблика однозначно указывает на одного
    unique = len(schools) == 1 or Similarity(public_name, schools[0]) > Similarity(public_name, schools[1])
    sure = unique and FioMatch(public_name, region, Org(schools[0])) == 'match'
    return {'status': 'ok' if sure else 'ambiguous', 'n_candidates': len(schools), **Org(schools[0])}


# ---------- задачи ----------

def ReadRaw():
    if not os.path.exists(RAW_FILE):
        return pd.DataFrame(columns=['search_by', 'search_query', 'status', 'org_status']).rename_axis('key')
    with open(RAW_FILE, encoding='utf-8') as file:
        raw = pd.DataFrame([json.loads(line) for line in file if line.strip()])
    return raw.drop_duplicates('key', keep='last').set_index('key')


def LoadInputs(raw=None):
    """Сначала ИНН: из файла и с сайта школы (госуслуги, mskobr), если он не совпадает с ИНН из файла.
    По ФИО директора с сайта школы — только школы без ИНН и паблики, у которых ни один ИНН не дал
    действующей организации (все ликвидированы или не найдены)"""
    orgs = pd.read_csv(ORGS_FILE, low_memory=False, dtype={'inn': 'string'}, usecols=['id', 'inn'])
    orgs = orgs.dropna(subset=['inn']).drop_duplicates()
    orgs['key'] = 'inn:' + orgs['inn']
    orgs['inn_source'] = 'file'

    publics = pd.read_csv(PUBLICS_FILE, low_memory=False,
                          dtype={c: 'string' for c in ['inn', 'gosuslugi_inn', 'dadata_inn', 'mskobr_inn']})
    schools = publics[publics['institution_type'].isin(INSTITUTION_TYPES)]
    site = pd.concat([schools[['id', col]].dropna().rename(columns={col: 'inn'}).assign(inn_source=source)
                      for col, source in SITE_INN_COLUMNS.items() if col in schools], ignore_index=True)
    site['key'] = 'inn:' + site['inn']
    site = site[~site.set_index(['id', 'key']).index.isin(orgs.set_index(['id', 'key']).index)]
    site = site.drop_duplicates(['id', 'key'])
    people = pd.concat([pd.read_csv(f, usecols=['id', name, head], low_memory=False)
                        .rename(columns={name: 'full_name', head: 'is_director'})
                        for f, (name, head) in PEOPLE_FILES.items() if os.path.exists(f)], ignore_index=True)
    directors = people[people['is_director'] == True].drop_duplicates('id')  # noqa: E712
    directors = directors[directors['full_name'].str.split().str.len() >= 2].set_index('id')['full_name'].str.strip()

    # ИНН с сайтов — первыми: их мало, и они актуальнее
    by_inn = pd.concat([site, orgs], ignore_index=True)[['id', 'key', 'inn_source']]
    no_inn = schools.loc[~schools['id'].isin(by_inn['id']), 'id']
    inn_failed = pd.Series(dtype='int64')
    if raw is not None and len(raw):
        search = by_inn['key'].map(raw['status'])
        failed = (search == 'not_found') | (by_inn['key'].map(raw['org_status']) == 'LIQUIDATED')
        # все ИНН паблика уже проверены и ни один не дал действующей организации
        all_failed = failed.groupby(by_inn['id']).all() & search.notna().groupby(by_inn['id']).all()
        inn_failed = pd.Series(all_failed[all_failed].index)
    fio = pd.concat([pd.DataFrame({'id': no_inn, 'reason': 'no_inn'}),
                     pd.DataFrame({'id': inn_failed, 'reason': 'inn_failed'})], ignore_index=True)
    fio = fio[fio['id'].isin(directors.index)]
    fio['key'] = 'fio:' + fio['id'].map(directors)
    # одно ФИО у нескольких пабликов — полные тёзки или дубли пабликов: ищем отдельно для каждого (регион и название свои)
    shared = fio['key'].duplicated(keep=False)
    fio.loc[shared, 'key'] += '#' + fio.loc[shared, 'id'].astype(str)
    info = publics.drop_duplicates('id').set_index('id')
    for col in ('public_name', 'institution_type', 'region'):
        fio[col] = fio['id'].map(info[col])
    fio['inn_source'] = 'director_fio'
    # сначала школы, потом детсады
    fio = fio.sort_values('institution_type', key=lambda t: t.map({t: i for i, t in enumerate(INSTITUTION_TYPES)}),
                          kind='stable')
    return by_inn, fio[['id', 'key', 'public_name', 'institution_type', 'region', 'reason', 'inn_source']]


def DoneKeys():
    if not os.path.exists(RAW_FILE):
        return set()
    with open(RAW_FILE, encoding='utf-8') as file:
        return {json.loads(line)['key'] for line in file if line.strip()}


def SleepUntilLimitReset():
    """Когда обнуляется суточный лимит DaData, точно неизвестно (в полночь по Москве — нет) — проверяем раз в час"""
    log.info(f"Суточный лимит DaData исчерпан, повторим через {LIMIT_RETRY // 60} мин")
    time.sleep(LIMIT_RETRY)


def Scrape(limit=None):
    # проходы повторяются: после ИНН появляются ликвидированные школы, которые надо искать по ФИО
    while True:
        by_inn, by_fio = LoadInputs(ReadRaw())
        done = DoneKeys()
        keys = [k for k in list(dict.fromkeys(by_inn['key'])) + list(dict.fromkeys(by_fio['key'])) if k not in done][:limit]
        if not keys:
            break
        fio_info = by_fio.drop_duplicates('key').set_index('key')[['public_name', 'institution_type', 'region']]
        log.info(f"ИНН: {by_inn['key'].nunique()}, ФИО: {by_fio['key'].nunique()} "
                 f"(из них ИНН без результата: {(by_fio['reason'] == 'inn_failed').sum()}), "
                 f"уже собрано: {len(done)}, осталось: {len(keys)}")

        with tqdm(total=len(keys), desc='DaData', unit='org') as pbar:
            i = 0
            while i < len(keys):
                key = keys[i]
                search_by, query = key.split(':', 1)
                query = query.split('#')[0]
                try:
                    res = ByInn(query) if search_by == 'inn' else ByDirector(query, *fio_info.loc[key]) if key in fio_info.index else ByDirector(query)
                except DailyLimitError:
                    SleepUntilLimitReset()
                    continue
                if res['status'] != 'error':
                    with open(RAW_FILE, 'a', encoding='utf-8') as file:
                        file.write(json.dumps({'key': key, 'search_by': search_by, 'search_query': query, **res},
                                              ensure_ascii=False) + '\n')
                i += 1
                pbar.update(1)
        if limit:
            break


# ---------- справочники ----------

def OkvedNames(codes):
    names = {}
    for code in codes:
        found = Call('findById/okved2', {'query': code})
        names[code] = found[0]['value'] if found else None
    return names


def PublicNames(ids):
    """Название паблика: из groups_sites.csv, остальные — из ВК"""
    names = pd.read_csv(SITES_FILE, low_memory=False, usecols=['owner_id', 'public_name'])
    names = dict(zip(names['owner_id'].abs(), names['public_name']))
    missing = sorted(set(ids) - set(names))
    if missing:
        tokens = get_sites.CheckTokens()
        for i in range(0, len(missing), get_sites.BATCH_SIZE):
            tokens.append(tokens.pop(0))
            groups = get_sites.FetchBatch(tokens, ','.join(map(str, missing[i:i + get_sites.BATCH_SIZE])))
            names.update({g['id']: g.get('name') for g in groups or []})
            time.sleep(get_sites.THROTTLE)
    return names


# ---------- сборка таблицы ----------

COLUMNS = ['id', 'public_name', 'inn_source', 'search_by', 'search_query', 'search_status', 'n_candidates', 'replaced_inn', 'inn',
           'ogrn', 'org_name',
           'org_full_name', 'org_status', 'liquidation_date', 'director', 'director_position', 'director_since',
           'reg_date', 'legal_address', 'main_okved_code', 'main_okved']


def BuildTable():
    raw = ReadRaw()
    by_inn, by_fio = LoadInputs(raw)
    raw = raw.rename(columns={'status': 'search_status'})
    res = pd.concat([by_inn, by_fio], ignore_index=True)
    res = res[res['key'].isin(raw.index)].join(raw, on='key')
    res['inn'] = res['inn'].fillna(res['search_query'].where(res['search_by'] == 'inn'))
    # найденное по ФИО — проверяем по региону и названию паблика: другой регион или номер — mismatch, без общих примет — ambiguous
    info = pd.read_csv(PUBLICS_FILE, low_memory=False, usecols=['id', 'region']).drop_duplicates('id').set_index('id')['region']
    by_fio_ok = (res['search_by'] == 'fio') & (res['search_status'] == 'ok')
    match = pd.Series({i: FioMatch(r['public_name'], info.get(r['id']), r) for i, r in res[by_fio_ok].iterrows()}, dtype=object)
    res.loc[match.index[match == 'mismatch'], 'search_status'] = 'mismatch'
    res.loc[match.index[match == 'weak'], 'search_status'] = 'ambiguous'

    # ИНН без результата (ликвидирован или не найден) заменяем найденной организацией:
    # по ИНН с сайта — если все ИНН из файла без результата; по ФИО директора — если без результата все ИНН.
    # Заменённые ИНН — в колонке replaced_inn
    failed = (res['search_status'] == 'not_found') | (res['org_status'] == 'LIQUIDATED')
    is_file = res['inn_source'] == 'file'
    is_site = res['inn_source'].isin(SITE_INN_COLUMNS.values())
    file_failed = failed[is_file].groupby(res.loc[is_file, 'id']).all()
    by_site = set(res.loc[is_site & ~failed & (res['search_status'] == 'ok'), 'id']) & set(file_failed[file_failed].index)
    by_fio = set(res.loc[(res['reason'] == 'inn_failed') & (res['search_status'] == 'ok'), 'id'])
    drop = (res['id'].isin(by_fio) & (res['search_by'] == 'inn')) | (res['id'].isin(by_site) & is_file)
    old_inns = res[drop].groupby('id')['inn'].agg(lambda x: '; '.join(dict.fromkeys(x)))
    res = res[~drop]
    res = res[~((res['reason'] == 'inn_failed') & ~res['id'].isin(by_fio))]
    res['replaced_inn'] = res['id'].map(old_inns).where((res['search_by'] == 'fio') | res['inn_source'].isin(SITE_INN_COLUMNS.values()))

    okved = OkvedNames(sorted(res['main_okved_code'].dropna().unique()))
    res['main_okved'] = res['main_okved_code'].map(okved)
    res['n_candidates'] = res.get('n_candidates', pd.Series(dtype='Int64')).astype('Int64')
    res['public_name'] = res['id'].map(PublicNames(res['id'].unique()))

    res = res.reindex(columns=COLUMNS).sort_values(['search_by', 'id'], ascending=[False, True])
    res.to_csv(OUTPUT_FILE, index=False)
    log.info(f"Строк: {len(res)} ({res['search_status'].value_counts().to_dict()}) -> {OUTPUT_FILE}")


if __name__ == '__main__':
    if not TOKEN:
        sys.exit("Нет DADATA_TOKEN в .env")
    if '--build' not in sys.argv:
        args = [int(a) for a in sys.argv[1:] if a.isdigit()]
        Scrape(*args)
    BuildTable()
    build_reference.BuildReference()  # ИНН из DaData -> колонка dadata_inn опорного файла
