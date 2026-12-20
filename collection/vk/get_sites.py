import os
import re
import time
import logging
import requests
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

TOKENS = [v for k, v in sorted(os.environ.items()) if k.startswith('TOKEN_')]
VK_API_VERSION = "5.139"
API_URL = "https://api.vk.com/method/groups.getById"

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
GROUPS_FILE = os.path.join(DATA_DIR, 'reference', 'id_groups.csv')
OUTPUT_FILE = os.path.join(DATA_DIR, 'vk', 'groups_sites.csv')
ERRORS_FILE = os.path.join(DATA_DIR, 'logs', 'groups_sites_errors.log')

BATCH_SIZE = 500
MAX_RETRIES = 3
REQUEST_TIMEOUT = 15
THROTTLE = 0.34
SLEEP_ON_RATE_LIMIT = 30

GOV_ORG_ACTIVITY = 'Государственная организация'

RATE_LIMIT_CODES = {6, 9}
DEAD_TOKEN_CODES = {5, 8, 17, 29}

GOSWEB_REGION = re.compile(r'-r(\d+)\.gosweb\.gosuslugi\.ru$')
HOST = re.compile(r'(?:https?://)?((?:[\w-]+\.)+(?:xn--[a-z0-9-]+|[a-zа-яё]{2,}))(?=[/:?#\s,;]|$)', re.IGNORECASE)

KINDERGARTEN = re.compile(
    r'\b\w*Д[АБК]?ОУ\b|\b\w*ДО[АБК]У\b|\b\w*ДОО\b|\bДСКВ\b|\bЦРР\b|\bд/с\b|\bд\.\s?с(?:ад)?\b(?!\.)|\bДС\b|детск[а-яё]*[\s_-]+сад|детсад'
    r'|\bясл[иь]|дошкольн|центр\w* развития ребен?ё?нка',
    re.IGNORECASE)
# явные признаки школы
SCHOOL = re.compile(
    r'\b[СОН]?ОШ\b|\bСШ\b|\w*СОШ\w*|\w*ООШ\w*|\bУИОП\b|\bЦО\b|(?<!до)школ|гимнази|лице[йя]|кадетск|центр образования'
    r'|интернат|образовательн\w* комплекс|образовательн\w* центр\w*\s*(?:№|N\s*\d|\d|им\.|имени)|учебно-воспитательн',
    re.IGNORECASE)
# аббревиатуры школ, в т.ч. склеенные (МАОУСШ, МОУНОШ) и коррекционные/интернаты (ШИ, КШИ, СКШ) — только заглавными
SCHOOL_ABBR = re.compile(
    r'\b(?:[А-ЯЁ]{0,6}(?:СШ|НШ|НОШ|ООШ|СОШ|ОШИ|КШИ|СКШИ|СКОШИ|ОУШ)|ШИ|ОШ|КШ|СКШ|ШОВЗ|УВК|ОЦ|КЦО|РЦО)\b')
# аббревиатуры ОУ без «Д» (МБОУ, МКОУ, ГБОУ...) — школа, только если нет признаков сада
SCHOOL_OU = re.compile(r'\b(?!\w*[ПД][АБК]?ОУ\b)\w*ОУ\b|\bМО[АБК]У\b|\bМОБУ\w*', re.IGNORECASE)
# доп. образование, спорт, колледжи — не общеобразовательные школы
NOT_SCHOOL = re.compile(
    r'\bДШИ\b|\bДЮСШ\w*|\bСШОР\b|\bДДТ\b|\bЦДТ\b|\bДО\b|\bУДО\b|\bМБУДО\b|\w*ПОУ\b|дополнительн\w* образован'
    r'|школ\w* искусств|музыкальн\w* школ|художественн\w* школ|спортивн\w* школ|дом\w* творчества'
    r'|колледж|техникум|университет|институт'
    r'|дом\w*\s*-?\s*интернат|психоневрологическ|престарел|инвалидов|социального обслуживания|дом\w* заботы|воскресн'
    r'|(?-i:\b(?:ФГБОУ|ФГАОУ|ЧОУ|ГОУ)\s+ВО\b)',
    re.IGNORECASE)

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%H:%M:%S',
    handlers=[logging.StreamHandler(), logging.FileHandler(ERRORS_FILE, encoding='utf-8')],
)
log = logging.getLogger(__name__)


def GetIDs():
    ids = pd.read_csv(GROUPS_FILE)['owner_id'].abs().drop_duplicates()
    return ids.to_list()


def CheckTokens():
    """Оставляет только токены, которые отвечают без ошибки"""
    alive = []
    for i, token in enumerate(TOKENS, 1):
        data = requests.get(API_URL, params={"group_ids": 1, "access_token": token, "v": VK_API_VERSION},
                            timeout=REQUEST_TIMEOUT).json()
        if 'error' in data:
            log.warning(f"Токен #{i} не работает: [{data['error'].get('error_code')}] {data['error'].get('error_msg')}")
        else:
            alive.append(token)
    log.info(f"Рабочих токенов: {len(alive)} из {len(TOKENS)}")
    return alive


def Hosts(site):
    """Все домены из поля site — паблики иногда пишут несколько ссылок или мусор"""
    return [h.lower().removeprefix('www.') for h in HOST.findall(site)]


def ClassifySite(site):
    """Возвращает (тип сайта, домен, код региона)"""
    if not site or not site.strip():
        return 'none', None, None
    hosts = Hosts(site)
    if not hosts:
        return 'other', None, None
    for host in hosts:
        if host.endswith('gosuslugi.ru'):
            match = GOSWEB_REGION.search(host)
            return 'gosuslugi', host, int(match.group(1)) if match else None
    host = hosts[0]
    if host in ('vk.com', 'vk.ru', 'm.vk.com', 'vk.me'):
        return 'vk', host, None
    return 'regular', host, None


def ClassifyInstitution(name):
    """school / kindergarten / school_kindergarten / other по ключам в названии паблика"""
    if not isinstance(name, str) or NOT_SCHOOL.search(name):
        return 'other'
    kg = bool(KINDERGARTEN.search(name))
    sch = bool(SCHOOL.search(name) or SCHOOL_ABBR.search(name)) or (not kg and bool(SCHOOL_OU.search(name)))
    if kg and sch:
        return 'school_kindergarten'
    return 'kindergarten' if kg else 'school' if sch else 'other'


def FetchBatch(tokens, batch):
    """Запрашивает батч, переключаясь между токенами. Мёртвые токены удаляются из списка"""
    attempt = 0
    while tokens and attempt < MAX_RETRIES:
        token = tokens[attempt % len(tokens)]
        try:
            data = requests.get(API_URL, params={
                "group_ids": batch,
                "fields": "site,activity,verified",
                "access_token": token,
                "v": VK_API_VERSION,
                "lang": "ru",
            }, timeout=REQUEST_TIMEOUT).json()
        except requests.exceptions.RequestException as e:
            log.warning(f"Ошибка запроса: {e}. Повтор {attempt + 1}/{MAX_RETRIES}")
            attempt += 1
            time.sleep(5 * attempt)
            continue

        if 'response' in data:
            return data['response']['groups']

        code = data['error'].get('error_code')
        msg = data['error'].get('error_msg')
        if code in DEAD_TOKEN_CODES:
            log.warning(f"Токен отключён: [{code}] {msg}")
            tokens.remove(token)
        elif code in RATE_LIMIT_CODES:
            log.warning(f"Лимит запросов: [{code}] {msg}. Ждём {SLEEP_ON_RATE_LIMIT} с")
            time.sleep(SLEEP_ON_RATE_LIMIT)
            attempt += 1
        else:
            log.warning(f"Ошибка API: [{code}] {msg}. Повтор {attempt + 1}/{MAX_RETRIES}")
            attempt += 1
            time.sleep(5 * attempt)

    log.error(f"Батч пропущен: {batch[:60]}...")
    return None


def GetSites():
    tokens = CheckTokens()
    if not tokens:
        log.error("Нет рабочих токенов")
        return

    ids = GetIDs()
    batches = [",".join(map(str, ids[i:i + BATCH_SIZE])) for i in range(0, len(ids), BATCH_SIZE)]
    log.info(f"Пабликов: {len(ids)}, батчей: {len(batches)}")

    rows = []
    skipped = 0
    for batch in tqdm(batches, desc="Обработка батчей", unit="batch"):
        tokens.append(tokens.pop(0))  # распределяем батчи по токенам по кругу
        groups = FetchBatch(tokens, batch)
        if groups is None:
            skipped += 1
            if not tokens:
                log.error("Все токены отключились, сбор остановлен")
                break
            continue

        for group in groups:
            site = group.get('site') or ''
            site_type, host, region = ClassifySite(site)
            rows.append({
                "owner_id": -abs(group['id']),
                "public_name": group.get('name'),
                "institution_type": ClassifyInstitution(group.get('name')),
                "site": site.strip() or None,
                "site_host": host,
                "site_type": site_type,
                "region_code": region,
                "activity": group.get('activity'),
                "is_gov_org": group['activity'] == GOV_ORG_ACTIVITY if 'activity' in group else None,  # закрытые паблики не отдают тематику
                "verified": group.get('verified'),
            })
        time.sleep(THROTTLE)

    df = pd.DataFrame(rows)
    df['region_code'] = df['region_code'].astype('Int64')
    df['verified'] = df['verified'].astype('Int64')
    df['is_gov_org'] = df['is_gov_org'].astype('boolean')
    df.to_csv(OUTPUT_FILE, index=False)

    log.info(f"Сохранено {len(df)} строк в {OUTPUT_FILE}; пропущено батчей: {skipped}")
    log.info(f"Типы сайтов:\n{df['site_type'].value_counts().to_string()}")
    log.info(f"Госорганизация (тематика): {df['is_gov_org'].sum()}, verified: {df['verified'].sum()}")


if __name__ == "__main__":
    GetSites()
