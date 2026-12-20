import os
import re
import sys
import gzip
import json
import time
import html
import random
import logging
import threading
import concurrent.futures
import requests
import pandas as pd
from tqdm import tqdm


def OpenText(path, mode='r', **kwargs):
    """Текстовый файл; .gz читается и дописывается как сжатый"""
    if path.endswith('.gz'):
        return gzip.open(path, mode + 't', encoding='utf-8', **kwargs)
    return open(path, mode, encoding='utf-8', **kwargs)


# пути от папки скрипта — чтобы работало из любой текущей директории
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
PUBLICS_FILE = os.path.join(DATA_DIR, 'orgs', 'reference_publics.csv')
RAW_FILE = os.path.join(DATA_DIR, 'sites', 'raw', 'gosweb_raw.jsonl')
INN_RAW_FILE = os.path.join(DATA_DIR, 'sites', 'raw', 'gosweb_inn_raw.jsonl')
SCHOOLS_FILE = os.path.join(DATA_DIR, 'sites', 'info', 'school_info.csv')
PEOPLE_FILE = os.path.join(DATA_DIR, 'sites', 'people', 'school_people.csv')
PEOPLE_LINKS_FILE = os.path.join(DATA_DIR, 'sites', 'people', 'school_people_links.csv')
# детские сады — отдельные файлы
KG_RAW_FILE = os.path.join(DATA_DIR, 'sites', 'raw', 'gosweb_kg_raw.jsonl')
# личные страницы сотрудников и страница «Образование» (численность обучающихся)
PROFILES_RAW_FILE = os.path.join(DATA_DIR, 'sites', 'raw', 'gosweb_profiles_raw.jsonl.gz')
KG_INFO_FILE = os.path.join(DATA_DIR, 'sites', 'info', 'kindergarten_info.csv')
KG_PEOPLE_FILE = os.path.join(DATA_DIR, 'sites', 'people', 'kindergarten_people.csv')
KG_PEOPLE_LINKS_FILE = os.path.join(DATA_DIR, 'sites', 'people', 'kindergarten_people_links.csv')
LOG_FILE = os.path.join(DATA_DIR, 'logs', 'gosweb_errors.log')

SCHOOL_TYPES = ['school', 'school_kindergarten']
# правдоподобные диапазоны — значения вне них обнуляем (сырые пары остаются в *_raw)
VALID_RANGES = {
    'grads_11': (1, 1000), 'grads_9': (1, 1500), 'university_pct': (0, 100), 'ege_avg': (20, 100),
    'mto_seats': (1, 10000), 'mto_rooms': (1, 500), 'mto_computers': (1, 5000),
}
# демо-значения из шаблона сайта на госвебе (147 выпускников / 91,7% / 73,64; 990 мест / 39 кабинетов / 228 компьютеров)
TEMPLATE_ACHIEVEMENTS = {'grads_11': 147, 'university_pct': 91.7, 'ege_avg': 73.64}
TEMPLATE_MTO = {'mto_seats': 990, 'mto_rooms': 39, 'mto_computers': 228}

PAGES = {
    'achievements': '/nasha-shkola/dostizheniya-i-pobedy/',
    'leadership': '/svedeniya-ob-obrazovatelnoy-organizatsii/rukovodstvo/',
    'teachers': '/svedeniya-ob-obrazovatelnoy-organizatsii/pedagogicheskiy-sostav/?recNum=1000',
    'mto': '/svedeniya-ob-obrazovatelnoy-organizatsii/materialno-tehnicheskoe-obespechenie-dostupnaya-sreda/',
}
KG_PAGES = {
    'leadership': PAGES['leadership'],
    'teachers': PAGES['teachers'],
    'mto': '/svedeniya-ob-obrazovatelnoy-organizatsii/materialno-tehnicheskoe-obespechenie-obrazovatelnogo-protsessa/',
    'requisites': '/svedeniya-ob-obrazovatelnoy-organizatsii/osnovnye-svedeniya/',  # адрес и ИНН
}
# адрес в «Основных сведениях» старого шаблона (блок учредителя свёрстан иначе и сюда не попадает)
ADDRESS = re.compile(r'gw-content-small-title">\s*(?:Юридический\s+)?[Аа]дрес\s*</div>\s*<p[^>]*>(.*?)</p>', re.S)
GOSWEB_REGION = re.compile(r'-r(\d+)\.gosweb\.gosuslugi\.ru$')
# материальная база детсада — свободный текст: признаки наличия и пара чисел
KG_FEATURES = {
    'has_pool': r'(?<!мини-)(?<!сухой )(?<!сухого )бассейн',
    'has_music_hall': r'музыкальн\w*\s+зал',
    'has_sport_hall': r'(?:физкультурн|спортивн)\w*\s+зал',
    'has_speech_therapist': r'логопед',
    'has_psychologist': r'психолог',
    'has_sensory_room': r'сенсорн',
    'has_medical_room': r'медицинск\w*\s+(?:кабинет|блок)|медкабинет',
    'has_computers': r'компьютер|ноутбук',
}
KG_GROUPS = re.compile(r'(\d{1,2})\s+(?:групп\w*|групповых\s+(?:помещени|ячеек|комнат)\w*)\b'
                       r'|групп\w*(?:\s+(?:помещени|ячеек|комнат)\w*)?\s*[–—:-]\s*(\d{1,2})\b', re.I)
# площадь здания, а не отдельного кабинета
KG_AREA = re.compile(r'площад\w*\s+(?:здани|детского\s+сада|учреждени|ДОУ|корпус)\w*[^.]{0,40}?(\d[\d\s]{1,6}(?:[.,]\d+)?)\s*(?:кв\.?\s*м|м2|м²)', re.I)
# руководитель детсада: «заведующий», «и.о. заведующего», иногда «директор»
KG_HEAD_POSITION = re.compile(r'^(?:и\.?\s?о\.?|врио|исполняющ\w*\s+обязанности)?\s*(?:заведующ|директор)\w*(?!\s+(?:хоз|библ|склад|канцел|отдел|производ|кабинет|по\b))',
                              re.IGNORECASE)

# реквизиты учреждения (ИНН, КПП, ОГРН) — на странице «Основные сведения»
REQUISITES_PAGE = '/svedeniya-ob-obrazovatelnoy-organizatsii/osnovnye-svedeniya/'
TABLE_BLOCK = re.compile(r'tpl-component-gw-table-list')
FEATURE_ROW = re.compile(r'<dt class="feature-name">(.*?)</dt>\s*<dd class="feature-val">(.*?)</dd>', re.S)
ANCHOR = re.compile(r'class="tpl-anchor" id="([^"]*)"')
INN = re.compile(r'\bИНН\b\D{0,20}?(\d{10}|\d{12})\b')
# хосты, которые не являются сайтом конкретной школы
SKIP_HOSTS = {'gosuslugi.ru', 'gosweb.gosuslugi.ru'}

WORKERS = 3
DELAY = (1.0, 2.0)  # пауза между запросами одного потока, сек
REQUEST_TIMEOUT = 30
RETRY_LIMIT = 3
PAUSE_ON_BLOCK = 600
MAX_BLOCKS_IN_ROW = 3
MAX_TEACHER_PAGES = 50

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 '
                  '(KHTML, like Gecko) Chrome/129.0 Safari/537.36',
    'Accept-Language': 'ru',
}
BLOCK_MARKERS = re.compile(r'Request Rejected|support ID|captcha|капч', re.IGNORECASE)

# руководитель школы по должности: «директор», «и.о. директора», «начальник» (кадетские), «руководитель школы»
DIRECTOR_POSITION = re.compile(
    r'^(?:и\.?\s?о\.?|врио|временно исполняющ\w*\s+обязанности|исполняющ\w*\s+обязанности)?\s*'
    r'(?:директор|начальник|руководитель)\w{0,2}(?![\w-])'
    r'(?!\s+(?:по|отдел|лагер|структур|филиал|центр|клуб|музе|шк\w*\s+(?:спорт|музе|театр)))',
    re.IGNORECASE)
NOT_DIRECTOR_POSITION = re.compile(
    r'замест|советник|помощник|лагер|точки роста'
    r'|руководитель\s+(?!(?:школы|учреждения|организации|гимназии|лицея|оо)\b)\S',
    re.IGNORECASE)
DIRECTOR_SECTION = re.compile(r'^(?:директор|руководитель|начальник)(?!.*(?:замест|структурн|филиал|лагер))', re.IGNORECASE)
# в разделе «Директор» должность иногда — предмет или пусто, но эти люди точно не директор
NOT_DIRECTOR_IN_SECTION = re.compile(r'замест|советник|помощник|бухгалтер|методист|психолог|социальн|заведующ',
                                     re.IGNORECASE)

write_lock = threading.Lock()
block_lock = threading.Lock()
stop_event = threading.Event()
resume_at = [0.0]
blocks_in_row = [0]
# последний сайт, ответивший нормально, — по нему проверяем, бан это или 403 только у одного сайта
last_ok_host = [None]
CONTROL_HOST = 'sh49-khv.gosuslugi.ru'  # до первого удачного ответа в прогоне

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s][%(threadName)s] %(message)s',
    datefmt='%H:%M:%S',
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE, encoding='utf-8')],
)
log = logging.getLogger(__name__)


class BlockedError(Exception):
    """Сайт ответил страницей блокировки / лимитом запросов"""


# ---------- парсинг ----------

def Text(fragment):
    text = html.unescape(re.sub(r'<[^>]+>', ' ', fragment or '')).replace('\u200b', '')
    return re.sub(r'\s+', ' ', text).strip()


def Content(page):
    """Основная часть страницы без меню и подвала"""
    i, j = page.find('<!-- content -->'), page.find('<!-- /content -->')
    return page[i:j] if i != -1 and j != -1 else page


def Number(value):
    match = re.search(r'\d+(?:[.,]\d+)?', (value or '').replace('\xa0', '').replace(' ', ''))
    return float(match.group().replace(',', '.')) if match else None


def FactPairs(page):
    """Пары (значение, подпись) из блоков-счётчиков gw-block-fact"""
    pairs = []
    for block in re.findall(r'tpl-component-gw-block-fact.*?</div></div></div>', Content(page), re.S):
        for value, label in re.findall(r'tpl-text-header6[^>]*>(.*?)</div>\s*<div class="tpl-text-default-paragraph">(.*?)</div>',
                                       block, re.S):
            value, label = Text(value), Text(label)
            # бывает, что школа перепутала поля местами
            if not re.match(r'\d', value) and re.match(r'\d', label):
                value, label = label, value
            pairs.append((value, label))
    return pairs


def FirstMatch(pairs, pattern):
    for value, label in pairs:
        if re.search(pattern, label, re.IGNORECASE):
            return Number(value)
    return None


def ParseAchievements(page):
    pairs = FactPairs(page)
    return {
        'grads_11': FirstMatch(pairs, r'выпускник\w*.*\b11\b'),
        'grads_9': FirstMatch(pairs, r'выпускник\w*.*\b9\b'),
        'university_pct': FirstMatch(pairs, r'поступ\w*.*(вуз|высш)'),
        'ege_avg': FirstMatch(pairs, r'балл\w*.*ЕГЭ|ЕГЭ.*балл'),
        'achievements_raw': pairs,
    }


def ParseAddress(page, requisites=None):
    """Юридический адрес из реквизитов, иначе — поле «Адрес» в сведениях об учреждении"""
    address = (requisites or {}).get('Юридический адрес')
    if not address:
        match = ADDRESS.search(page)
        address = Text(match.group(1)) if match else None
    return address or None


def ParseKgMTO(page):
    text = Text(Content(page))
    groups = [int(next(g for g in m.groups() if g)) for m in KG_GROUPS.finditer(text)]
    areas = [Number(m.group(1)) for m in KG_AREA.finditer(text)]
    return {
        **{name: bool(re.search(pattern, text, re.I)) for name, pattern in KG_FEATURES.items()},
        'kg_groups': max([g for g in groups if 1 <= g <= 60], default=None),
        'kg_area_m2': max([a for a in areas if a and 50 <= a <= 50000], default=None),
        'mto_text_length': len(text),
    }


def ParseMTO(page):
    pairs = FactPairs(page)
    res = {
        'mto_seats': FirstMatch(pairs, r'учебн\w* мест'),
        'mto_rooms': FirstMatch(pairs, r'кабинет'),
        'mto_computers': FirstMatch(pairs, r'компьютер'),
        'mto_raw': pairs,
    }
    res['mto_source'] = 'facts' if any(res[k] is not None for k in ('mto_seats', 'mto_rooms', 'mto_computers')) else None

    # запасной вариант — свободный текст страницы по шаблону Минпросвещения
    text = Text(re.sub(r'<script.*?</script>|<style.*?</style>', ' ', Content(page), flags=re.S))
    fallback = {
        'mto_seats': r'(\d+)\s+учебн\w*\s+мест',
        'mto_rooms': r'(\d+)\s+(?:оборудованн\w+\s+)?учебн\w*\s+кабинет',
        'mto_computers': r'общее\s+число\s+компьютеров\s*[-–—:]?\s*(\d+)',
    }
    for key, pattern in fallback.items():
        if res[key] is None:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                res[key] = float(match.group(1))
                res['mto_source'] = res['mto_source'] or 'text'
    return res


def Photo(host, src):
    """Абсолютная ссылка на фото; svg — заглушка без фото"""
    if not src or src.lower().split('?')[0].endswith('.svg'):
        return None
    return src if src.startswith('http') else f'https://{host}{src}'


def StaffCards(host, fragment, role_group, section=None):
    """Карточки старого шаблона госвеба (блок gw-staff: object-item с img title)"""
    people = []
    for card in fragment.split("<div class='object-item'>")[1:]:
        name = re.search(r'contacts-object-info tpl-text-header3">\s*<a href="([^"]*)"[^>]*>(.*?)</a>', card, re.S)
        if not name:
            continue
        position = re.search(r'contacts-object-info-subname[^"]*">(.*?)</div>', card, re.S)
        img = re.search(r"<img[^>]*src='([^']*)'", card)
        people.append({
            'role_group': role_group,
            'section': section,
            'full_name': Text(name.group(2)),
            'position': Text(position.group(1)) if position else None,
            'photo_url': Photo(host, img.group(1) if img else None),
            'profile_url': f'https://{host}{name.group(1)}',
        })
    return people


def PersonCards(host, fragment, role_group):
    """Карточки шаблона детских садов (gw-person-card: должность и ФИО отдельными полями)"""
    people = []
    parts = re.split(r'<(?:a|div)\b([^>]*class="[^"]*\bgw-person-card")[^>]*>', fragment)
    for tag, card in zip(parts[1::2], parts[2::2]):
        name = re.search(r'gw-person-card__name[^"]*"[^>]*>(.*?)</(?:a|div)>', card, re.S)
        if not name:
            continue
        position = re.search(r'gw-person-card__job"[^>]*>(.*?)</div>', card, re.S)
        position = Text(position.group(1)).rstrip(' ,-–') if position else None
        img = re.search(r'<img[^>]*src="([^"]*)"', card)
        profile = re.search(r'href="([^"]*)"', tag) or re.search(r'href="([^"]*)"[^>]*class="gw-person-card__name', card)
        people.append({
            'role_group': role_group,
            'section': None,
            'full_name': Text(name.group(1)),
            'position': position or None,
            'photo_url': Photo(host, img.group(1) if img else None),
            'profile_url': f'https://{host}{profile.group(1)}' if profile else None,
        })
    return people


def ParseLeadership(host, page):
    people = []
    # разделы «Директор», «Заместители» и т.п.; карточки до первого заголовка — без раздела
    sections = re.split(r'<h2 class="(?:gw-section-header|tpl-text-header2)">(.*?)</h2>', Content(page), flags=re.S)
    for i in range(0, len(sections), 2):
        section = Text(sections[i - 1]) if i else None
        for card in sections[i].split('gw-personal-card gw-personal-card_wrapper')[1:]:
            name = re.search(r'gw-personal-card__name"[^>]*>(.*?)</a>', card, re.S)
            if not name:
                continue
            position = re.search(r'gw-personal-card__name-subscription">(.*?)</div>', card, re.S)
            img = re.search(r'gw-personal-card__img"\s+src="([^"]*)"', card)
            profile = re.search(r'gw-personal-card__name"\s+href="([^"]*)"', card)
            people.append({
                'role_group': 'leadership',
                'section': section,
                'full_name': Text(name.group(1)),
                'position': Text(position.group(1)) if position else None,
                'photo_url': Photo(host, img.group(1) if img else None),
                'profile_url': f'https://{host}{profile.group(1)}' if profile else None,
            })
        people += StaffCards(host, sections[i], 'leadership', section)
    return people or PersonCards(host, Content(page), 'leadership')


def NextPage(page):
    """Ссылка стрелки «следующая страница» или None на последней"""
    match = re.search(r'<a class="gw-arrow-button gw-arrow-button_right"\s+href="([^"]+)"', Content(page))
    return html.unescape(match.group(1)) if match else None


def ParseTeachers(host, page):
    people = []
    for card in Content(page).split('gw-person-info-card gw-last-child-mb0')[1:]:
        name = re.search(r'gw-person-info-card__name"[^>]*>(.*?)</a>', card, re.S)
        if not name:
            continue
        position = re.search(r'gw-person-info-card__position">(.*?)</div>', card, re.S)
        img = re.search(r'gw-person-info-card__img"\s+src="([^"]*)"', card)
        profile = re.search(r'gw-person-info-card__name"\s+href="([^"]*)"', card)
        people.append({
            'role_group': 'teacher',
            'section': None,
            'full_name': Text(name.group(1)),
            'position': Text(position.group(1)) if position else None,
            'photo_url': Photo(host, img.group(1) if img else None),
            'profile_url': f'https://{host}{profile.group(1)}' if profile else None,
        })
    people += StaffCards(host, Content(page), 'teacher')
    return people or PersonCards(host, Content(page), 'teacher')


def ParseRequisites(page):
    """Реквизиты самой школы. На странице есть и реквизиты учредителя — их блок пропускаем"""
    blocks = []
    for block in TABLE_BLOCK.split(page)[1:]:
        anchor = ANCHOR.search(block[:500])
        rows = {Text(k): Text(v) for k, v in FEATURE_ROW.findall(block)}
        if 'ИНН' in rows:
            blocks.append((anchor.group(1) if anchor else '', rows))
    own = [rows for anchor, rows in blocks if anchor.startswith('rekvizit')] or \
          [rows for anchor, rows in blocks if 'uchredit' not in anchor]
    if own:
        rows = own[0]
        return {'requisites_source': 'table', 'inn': re.sub(r'\D', '', rows.get('ИНН', '')) or None,
                'kpp': re.sub(r'\D', '', rows.get('КПП', '')) or None,
                'ogrn': re.sub(r'\D', '', rows.get('ОГРН', '')) or None, 'requisites': rows}
    # нестандартная вёрстка — первый ИНН в тексте страницы
    match = INN.search(Text(Content(page)))
    return {'requisites_source': 'text' if match else None, 'inn': match.group(1) if match else None}


# ---------- загрузка ----------

def WaitIfPaused():
    while not stop_event.is_set() and time.time() < resume_at[0]:
        time.sleep(5)


def RegisterBlock(host, reason):
    with block_lock:
        if time.time() < resume_at[0]:
            return  # пауза уже объявлена другим потоком
        blocks_in_row[0] += 1
        log.error(f"Похоже на блокировку ({reason}) на {host}. Подряд: {blocks_in_row[0]}/{MAX_BLOCKS_IN_ROW}")
        if blocks_in_row[0] >= MAX_BLOCKS_IN_ROW:
            log.error("Слишком много блокировок подряд — останавливаю сбор")
            stop_event.set()
        else:
            log.error(f"Пауза {PAUSE_ON_BLOCK // 60} мин для всех потоков")
            resume_at[0] = time.time() + PAUSE_ON_BLOCK


def HostOnlyForbidden(session, host):
    """403 закрыт только этот сайт, если главная другого, недавно работавшего сайта открывается"""
    control = last_ok_host[0] if last_ok_host[0] != host else None
    control = control or CONTROL_HOST
    try:
        response = session.get(f'https://{control}/', timeout=REQUEST_TIMEOUT)
    except requests.exceptions.RequestException:
        return False
    return response.status_code == 200 and not BLOCK_MARKERS.search(response.text[:20000])


def Fetch(session, host, path):
    """Возвращает (status, html). 404 и редиректы с раздела — не ошибка"""
    url = f'https://{host}{path}'
    for attempt in range(1, RETRY_LIMIT + 1):
        WaitIfPaused()
        if stop_event.is_set():
            raise BlockedError('stopped')
        time.sleep(random.uniform(*DELAY))
        try:
            response = session.get(url, timeout=REQUEST_TIMEOUT)
        except requests.exceptions.SSLError:
            log.info(f"Сайт недоступен (SSL): {host}")
            return 'unreachable', ''
        except requests.exceptions.ConnectionError as e:
            # домен не существует — повторять бессмысленно
            if 'NameResolutionError' in str(e) or 'nodename nor servname' in str(e):
                log.info(f"Сайт недоступен (DNS): {host}")
                return 'unreachable', ''
            log.warning(f"Ошибка запроса {url}: {e.__class__.__name__}. Повтор {attempt}/{RETRY_LIMIT}")
            time.sleep(5 * attempt)
            continue
        except requests.exceptions.RequestException as e:
            log.warning(f"Ошибка запроса {url}: {e.__class__.__name__}. Повтор {attempt}/{RETRY_LIMIT}")
            time.sleep(5 * attempt)
            continue

        if response.status_code in (403, 429) or (BLOCK_MARKERS.search(response.text[:20000]) and 'gw-' not in response.text):
            if response.status_code == 403 and HostOnlyForbidden(session, host):
                log.warning(f"HTTP 403 только у {host} (другие сайты открываются) — пропускаю страницу {path}")
                return 403, ''
            RegisterBlock(host, f'HTTP {response.status_code}')
            continue
        if response.status_code >= 500:
            log.warning(f"HTTP {response.status_code} {url}. Повтор {attempt}/{RETRY_LIMIT}")
            time.sleep(5 * attempt)
            continue
        with block_lock:
            blocks_in_row[0] = 0
            if response.status_code == 200:
                last_ok_host[0] = host
        return response.status_code, response.text
    return None, ''


def ScrapeHost(host, pages=PAGES):
    session = requests.Session()
    session.headers.update(HEADERS)
    res = {'host': host, 'status': {}}
    for key, path in pages.items():
        status, page = Fetch(session, host, path)
        res['status'][key] = status
        if status == 'unreachable':
            res['status'] = {k: 'unreachable' for k in pages}
            break
        if status != 200:
            continue
        if key == 'achievements':
            res.update(ParseAchievements(page))
        elif key == 'mto':
            res.update(ParseKgMTO(page) if pages is KG_PAGES else ParseMTO(page))
        elif key == 'requisites':
            res.update(ParseRequisites(page))
            res['address'] = ParseAddress(page, res.get('requisites'))
        elif key == 'leadership':
            res['leadership'] = ParseLeadership(host, page)
        elif key == 'teachers':
            res['teachers'] = ParseTeachers(host, page)
            # часть сайтов игнорирует recNum — тогда идём по страницам через стрелку «вперёд»
            for _ in range(MAX_TEACHER_PAGES):
                next_page = NextPage(page)
                if not next_page:
                    break
                status, page = Fetch(session, host, next_page)
                if status != 200:
                    log.warning(f"{host}: страница педсостава {next_page} вернула {status}")
                    break
                res['teachers'] += ParseTeachers(host, page)
    return res


# ---------- личные страницы сотрудников ----------

EDUCATION_PAGE = '/svedeniya-ob-obrazovatelnoy-organizatsii/obrazovanie/'
PROFILE_WORKERS = 10
PROFILE_DELAY = (0.5, 1.5)
SMALL_TITLE = re.compile(r'gw-content-small-title"[^>]*>(.*?)</div>\s*<(?:p|div)[^>]*>(.*?)</(?:p|div)>', re.S)
PUPILS_CONTEXT = re.compile(r'численност|обучающихся|воспитанник', re.I)
# «Количество обучающихся 307» в карточке каждой образовательной программы
PUPILS_COUNT = re.compile(r'(?:Количество|Численность)\s+(?:обучающихся|учащихся|воспитанников|детей)\s*[:—-]?\s*(\d+)', re.I)
PROGRAM_TITLE = re.compile(r'(?:Основная\s+|Адаптированная\s+|Дополнительная\s+)?(?:обще)?образовательная\s+программа[^.]{0,160}', re.I)


def ProfilePairs(content):
    """Пары «название — значение» из типовых блоков госвеба"""
    pairs = {}
    for k, v in FEATURE_ROW.findall(content) + SMALL_TITLE.findall(content):
        key = Text(k)
        if key and key not in pairs:
            pairs[key] = Text(v)
    return pairs


def ScrapeProfileTask(task):
    url, kind = task
    host, path = re.match(r'https?://([^/]+)(/.*)', url).groups()
    session = requests.Session()
    session.headers.update(HEADERS)
    status, page = Fetch(session, host, path)
    res = {'url': url, 'kind': kind, 'status': {'page': status}}
    if status == 200:
        content = Content(page)
        if kind == 'education':
            text = Text(content)
            # численность обучающихся — куски текста вокруг ключевых слов
            res['snippets'] = [text[max(0, m.start() - 300):m.end() + 600] for m in PUPILS_CONTEXT.finditer(text)][:15]
            # каждое число — один раз, с названием ближайшей программы перед ним
            res['pupil_counts'] = []
            for m in PUPILS_COUNT.finditer(text):
                titles = list(PROGRAM_TITLE.finditer(text[max(0, m.start() - 400):m.start()]))
                res['pupil_counts'].append({'program': titles[-1].group().strip() if titles else None, 'n': int(m.group(1))})
            res['pairs'] = ProfilePairs(content)
        else:
            res['pairs'] = ProfilePairs(content)
            res['text'] = Text(content)[:4000]
    return res


def ProfileTasks():
    """Сначала школы (страница «Образование», руководство, педсостав), затем детсады;
    внутри — по кругу между сайтами, чтобы не нагружать один сайт подряд"""
    def RoundRobin(tasks):
        by_host = {}
        for url, kind in tasks:
            by_host.setdefault(url.split('/')[2], []).append((url, kind))
        queues = list(by_host.values())
        ordered = []
        for i in range(max(map(len, queues), default=0)):
            ordered += [q[i] for q in queues if i < len(q)]
        return ordered

    tasks = []
    for people_file, links_file, sites in ((PEOPLE_FILE, PEOPLE_LINKS_FILE, LoadSchools()),
                                           (KG_PEOPLE_FILE, KG_PEOPLE_LINKS_FILE, LoadKindergartens())):
        people = pd.read_csv(people_file, usecols=['person_id', 'role_group'], low_memory=False)
        links = pd.read_csv(links_file, usecols=['person_id', 'profile_url'], low_memory=False).merge(people, on='person_id')
        links = links.dropna(subset=['profile_url'])
        links = links[~links['profile_url'].str.contains('familiya-imya-otchestvo')]
        links = links.sort_values('role_group').drop_duplicates('profile_url')  # руководство раньше учителей
        hosts = sorted(set(sites['gosuslugi_site']) - SKIP_HOSTS)
        group = [(f'https://{h}{EDUCATION_PAGE}', 'education') for h in hosts]
        group += [(u, 'profile') for u in links['profile_url']]
        tasks += RoundRobin(group)
    return tasks


def ScrapeProfiles(limit=None, test=False):
    tasks = ProfileTasks()
    if test:  # проверка: личные страницы из разных школ
        tasks = [t for t in tasks if t[1] == 'profile'][::5000][:60]
    done = set()
    if os.path.exists(PROFILES_RAW_FILE):
        with OpenText(PROFILES_RAW_FILE) as file:
            for line in file:
                try:
                    done.add(json.loads(line)['url'])
                except json.JSONDecodeError:
                    continue
    todo = [t for t in tasks if t[0] not in done][:limit]
    log.info(f"Страниц: {len(tasks)}, уже собрано: {len(done)}, осталось: {len(todo)}")
    global DELAY
    DELAY = PROFILE_DELAY
    with concurrent.futures.ThreadPoolExecutor(max_workers=PROFILE_WORKERS) as pool, \
            tqdm(total=len(todo), desc='Страницы', unit='page') as pbar:
        # задачи подаются порциями, чтобы при остановке не висели тысячи отменённых
        for start in range(0, len(todo), 5000):
            futures = {pool.submit(ScrapeProfileTask, t): t for t in todo[start:start + 5000]}
            for future in concurrent.futures.as_completed(futures):
                try:
                    res = future.result()
                except BlockedError:
                    pbar.update(1)
                    continue
                except Exception as e:
                    log.exception(f"{futures[future][0]}: {e}")
                    pbar.update(1)
                    continue
                if not stop_event.is_set() and res['status']['page'] is not None:
                    with write_lock, OpenText(PROFILES_RAW_FILE, 'a') as file:
                        file.write(json.dumps(res, ensure_ascii=False) + '\n')
                pbar.update(1)
            if stop_event.is_set():
                break


def ScrapeKgHost(host):
    return ScrapeHost(host, KG_PAGES)


def ScrapeInnHost(host):
    session = requests.Session()
    session.headers.update(HEADERS)
    status, page = Fetch(session, host, REQUISITES_PAGE)
    res = {'host': host, 'status': {'requisites': status}}
    if status == 200:
        res.update(ParseRequisites(page))
    return res


def LoadPublics():
    """Паблики опорного файла с сайтом на госуслугах"""
    df = pd.read_csv(PUBLICS_FILE, dtype={'inn': 'string'}, low_memory=False)
    df['gosuslugi_site'] = df['site_host'].where(df['site_type'] == 'gosuslugi')
    return df.dropna(subset=['gosuslugi_site'])


def LoadSchools():
    df = LoadPublics()
    return df[df['institution_type'].isin(SCHOOL_TYPES)]


def GetHosts():
    return sorted(set(LoadSchools()['gosuslugi_site'].dropna()) - SKIP_HOSTS)


def LoadKindergartens():
    df = LoadPublics()
    return df[df['institution_type'] == 'kindergarten']


def GetAllHosts():
    """Все учреждения опорного файла — для ИНН"""
    return sorted(set(LoadPublics()['gosuslugi_site']) - SKIP_HOSTS)


def DoneHosts(raw_file=RAW_FILE):
    if not os.path.exists(raw_file):
        return set()
    with open(raw_file, encoding='utf-8') as file:
        return {json.loads(line)['host'] for line in file if line.strip()}


def Scrape(limit=None, scrape_host=ScrapeHost, hosts=None, raw_file=RAW_FILE):
    hosts = hosts or GetHosts()
    done = DoneHosts(raw_file)
    todo = [h for h in hosts if h not in done][:limit]
    log.info(f"Сайтов: {len(hosts)}, уже собрано: {len(done)}, осталось: {len(todo)}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool, \
            tqdm(total=len(todo), desc='Сайты', unit='site') as pbar:
        futures = {pool.submit(scrape_host, h): h for h in todo}
        for future in concurrent.futures.as_completed(futures):
            host = futures[future]
            try:
                res = future.result()
            except BlockedError:
                pbar.update(1)
                continue
            except Exception as e:
                log.exception(f"{host}: {e}")
                pbar.update(1)
                continue
            # не сохраняем сайт, если сбор оборвался — соберём при следующем запуске
            if not stop_event.is_set() and all(s is not None for s in res['status'].values()):
                with write_lock, open(raw_file, 'a', encoding='utf-8') as file:
                    file.write(json.dumps(res, ensure_ascii=False) + '\n')
            pbar.update(1)
            if stop_event.is_set():
                for f in futures:
                    f.cancel()
                break


# ---------- разбор личных страниц и страниц «Образование» ----------

# заголовки типовых блоков личной страницы госвеба -> колонка (None — блок пропускаем: контакты)
PROFILE_LABELS = [
    (r'Преподаваемые учебные предметы, курсы, дисциплины \(модули\)', 'subjects'),
    (r'Уровень \(уровни\) профессионального образования.{0,200}?квалификации', 'education'),
    (r'Ученая степень \(при наличии\)', 'academic_degree'),
    (r'Ученое звание \(при наличии\)', 'academic_title'),
    (r'Сведения о повышении квалификации(?: \(за последние 3 года\))?', 'courses'),
    (r'Сведения о профессиональной переподготовке(?: \(при наличии\))?', 'retraining'),
    (r'Сведения о продолжительности опыта.{0,250}?\(модулей\)', 'experience'),
    (r'Стаж работы по специальности', 'specialty_experience'),
    (r'Квалификация(?!\s*[:\-–—])', 'qualification'),
    (r'Наименование направления подготовки и \(или\) специальности', 'specialty'),
    (r'Наименование общеобразовательной программы.{0,150}?педагогический работник', None),
    (r'Профессиональные достижения', 'awards'),
    (r'Телефон|Электронная почта|Часы приема', None),
]
PROFILE_LABEL = re.compile('|'.join(f'(?P<f{i}>{label})' for i, (label, _) in enumerate(PROFILE_LABELS)))
# «Другие учителя истории Посмотреть всех ...» — список коллег в конце страницы
PROFILE_TAIL = re.compile(r'\sДругие\s(?:(?!Посмотреть всех).){0,200}Посмотреть всех')
# незаполненный шаблон и «нет»
PLACEHOLDER = re.compile(r'^\W*(?:укажите|нет|не\s*имее?т|не\s*имею|не\s*имеется|не\s*меет|отсутству\w*|отсутсвует|не\s*предусмотрен\w*)\b|^\W*$',
                         re.IGNORECASE)
EXPERIENCE_YEARS = re.compile(r'(?<![\d.,/])(\d{1,2})(?![\d]|[.,/]\d)')
CATEGORY = [
    ('высшая', re.compile(r'высш\w*\s+(?:квалификационн\w+\s+)?категори|категори\w*\s*[:\-–—]?\s*высш|^\W*высшая\W*$', re.I)),
    ('первая', re.compile(r'(?:перв\w*|\bI)\s+(?:квалификационн\w+\s+)?категори|категори\w*\s*[:\-–—]?\s*перв|^\W*первая\W*$', re.I)),
    ('соответствие должности', re.compile(r'соответстви\w*\s+(?:занимаемой\s+)?должност', re.I)),
]
HIGHER_EDUCATION = re.compile(r'высшее|высш\.|\bВО\b|бакалавр|магистр|специалитет|университет|институт|академи', re.I)
VOCATIONAL_EDUCATION = re.compile(r'средн\w*[\s-]*(?:проф|спец)|\bСПО\b|колледж|техникум|училищ', re.I)
COURSE_TITLE = re.compile(r'«[^»]{5,}»|"[^"]{5,}"|“[^”]{5,}”')
YEAR = re.compile(r'(?<!\d)(20[0-2]\d)(?!\d)')
MAX_TEXT = 3000
CURRENT_YEAR = int(time.strftime('%Y'))
MAX_PUPILS = 5000


def Value(text):
    text = text.strip(' .;,:-–—')
    return None if PLACEHOLDER.search(text) else text[:MAX_TEXT]


def Years(text, after=None):
    """Первое число лет (не часть даты); after — только после этих слов"""
    if not text:
        return None
    if after:
        m = re.search(after + r'.{0,40}', text, re.I)
        if not m:
            return None
        text = m.group()[len(re.match(after, m.group(), re.I).group()):]
    m = EXPERIENCE_YEARS.search(text)
    return int(m.group(1)) if m and int(m.group(1)) <= 70 else None


def ParseProfile(text):
    """Поля личной страницы: блоки между типовыми заголовками; затем нормированные признаки"""
    tail = PROFILE_TAIL.search(text)
    text = text[:tail.start()] if tail else text
    blocks = {}
    matches = list(PROFILE_LABEL.finditer(text))
    for m, nxt in zip(matches, matches[1:] + [None]):
        field = PROFILE_LABELS[int(m.lastgroup[1:])][1]
        value = Value(text[m.end():nxt.start() if nxt else len(text)])
        if field and value and field not in blocks:
            blocks[field] = value
    education, courses = blocks.get('education') or '', blocks.get('courses') or ''
    degree, title = blocks.get('academic_degree') or '', blocks.get('academic_title') or ''
    category_text = ' '.join(filter(None, [blocks.get('qualification'), text]))
    return {
        'subjects': blocks.get('subjects'),
        'education_level': 'высшее' if HIGHER_EDUCATION.search(education) else
                           'среднее профессиональное' if VOCATIONAL_EDUCATION.search(education) else None,
        'education': blocks.get('education'),
        'specialty': blocks.get('specialty'),
        'qualification_category': next((name for name, pattern in CATEGORY
                                        if pattern.search(blocks.get('qualification') or '')), None)
                                  or next((name for name, pattern in CATEGORY if pattern.search(category_text)), None),
        # в поле степени часто пишут категорию или «бакалавр» — берём только учёные степени и звания
        'academic_degree': degree if re.search(r'кандидат|доктор', degree, re.I) else None,
        'academic_title': title if re.search(r'доцент|профессор|научн\w* сотрудник', title, re.I) else None,
        'ped_experience_years': Years(text, r'Педагогический стаж') or Years(blocks.get('experience')),
        'total_experience_years': Years(text, r'Общий стаж(?: работы)?'),
        'specialty_experience_years': Years(blocks.get('specialty_experience')),
        'n_courses': len(COURSE_TITLE.findall(courses)) or (1 if courses else 0),
        # годы позже текущего — срок действия удостоверения, не год курса
        'last_course_year': max((y for y in map(int, YEAR.findall(courses)) if y <= CURRENT_YEAR), default=None),
        'courses': blocks.get('courses'),
        'retraining': blocks.get('retraining'),
        'awards': blocks.get('awards'),
    }


PROFILE_COLUMNS = list(ParseProfile('').keys())
_profiles = None


def LoadProfiles():
    """(разобранные личные страницы по url, число обучающихся по сайту) — файл большой, читаем один раз"""
    global _profiles
    if _profiles is None:
        profiles, pupils = {}, {}
        for r in ReadRaw(PROFILES_RAW_FILE):
            if r['kind'] == 'profile':
                parsed = ParseProfile(r.get('text') or '') if r['status']['page'] == 200 else {}
                profiles[r['url']] = {'profile_status': r['status']['page'], **parsed}
            elif r['status']['page'] == 200:
                pupils[r['url'].split('/')[2]] = Pupils(r.get('pupil_counts') or [])
        _profiles = profiles, pupils
    return _profiles


def Pupils(counts):
    """Обучающиеся по карточкам программ: общее образование (НОО, ООО, СОО и адаптированные) и дошкольное.
    Числа без названия программы — часто итог или повтор, их берём, только если подписанных нет (pupils_source)"""
    general = preschool = 0
    seen = set()
    for c in counts:
        title = (c['program'] or '').lower()
        if not title or (title[:60], c['n']) in seen or 'дополнительн' in title:
            continue
        seen.add((title[:60], c['n']))
        if 'дошкольн' in title[:60]:
            preschool += c['n']
        elif 'общего образования' in title or 'общеобразовательн' in title or 'отсталост' in title:
            general += c['n']
    source = 'programs' if general or preschool else None
    if not source:
        untitled = [c['n'] for c in counts if not c['program']]
        general, source = (max(untitled), 'page_number') if untitled else (None, None)
    valid = lambda n: n if n and n <= MAX_PUPILS else None
    return {'pupils': valid(general), 'pupils_preschool': valid(preschool), 'pupils_source': source}


def AddProfiles(people):
    """Колонки с личных страниц (по profile_url); profile_status — код ответа, пусто — страницу не скачивали"""
    profiles, _ = LoadProfiles()
    parsed = pd.DataFrame([profiles.get(u) or {} for u in people['profile_url']], index=people.index)
    parsed = parsed.reindex(columns=['profile_status'] + PROFILE_COLUMNS)
    for col in ('ped_experience_years', 'total_experience_years', 'specialty_experience_years', 'n_courses', 'last_course_year'):
        parsed[col] = parsed[col].astype('Int64')
    return pd.concat([people, parsed], axis=1)


def AddPupils(info, kindergarten=False):
    """Школа: pupils — общее образование, pupils_preschool — дошкольные группы.
    Детсад: одна колонка pupils — воспитанники (дошкольная программа или число без подписи)"""
    _, pupils = LoadProfiles()
    parsed = pd.DataFrame([pupils.get(h) or {} for h in info['gosuslugi_site']], index=info.index)
    parsed = parsed.reindex(columns=['pupils', 'pupils_preschool', 'pupils_source'])
    if kindergarten:
        parsed['pupils'] = parsed['pupils_preschool'].where(parsed['pupils_preschool'] > 0, parsed['pupils'])
        parsed = parsed.drop(columns='pupils_preschool')
    for col in parsed.columns.drop('pupils_source'):
        parsed[col] = parsed[col].astype('Int64')
    return pd.concat([info, parsed], axis=1)


# ---------- сборка таблиц ----------

SCHOOL_COLUMNS = ['grads_11', 'grads_9', 'university_pct', 'ege_avg', 'mto_seats', 'mto_rooms', 'mto_computers',
                  'mto_source', 'achievements_raw', 'mto_raw']


def ScrapeStatus(status):
    if all(s == 'unreachable' for s in status.values()):
        return 'unreachable'
    ok = sum(s == 200 for s in status.values())
    return 'ok' if ok == len(status) else 'partial' if ok else 'no_pages'


def ReadRaw(raw_file=RAW_FILE):
    """Читает собранное; недописанную последнюю строку (сбор ещё идёт) пропускает"""
    raw = []
    with OpenText(raw_file) as file:
        for line in file:
            try:
                raw.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return raw


def MarkDirectors(people):
    """is_director: по должности; если по должности никого — первый человек из раздела «Директор»"""
    pos = people['position'].fillna('').str.strip()
    lead = people['role_group'] == 'leadership'
    in_section = lead & people['section'].fillna('').str.match(DIRECTOR_SECTION)
    by_position = lead & pos.str.contains(DIRECTOR_POSITION) & ~pos.str.contains(NOT_DIRECTOR_POSITION)
    # «директор» нашёлся в разделе «Директор» — совпадения в других разделах (обычно опечатки) не считаем
    by_position &= in_section | ~people['id'].isin(people.loc[by_position & in_section, 'id'])
    by_section = in_section & ~pos.str.contains(NOT_DIRECTOR_IN_SECTION) & ~people['id'].isin(people.loc[by_position, 'id'])
    first_in_section = people[by_section].groupby('id').head(1).index
    is_director = by_position | people.index.isin(first_in_section)
    # один и тот же человек бывает продублирован карточкой — отмечаем один раз
    return is_director & ~people[['id', 'full_name']].duplicated() | is_director & people['full_name'].isna()


def BuildTables():
    raw = ReadRaw()
    # из опорного файла берём только id и название; сайт нужен лишь для связки
    links = LoadSchools()[['id', 'public_name', 'gosuslugi_site']]

    schools = pd.DataFrame([{
        'gosuslugi_site': r['host'],
        'scrape_status': ScrapeStatus(r['status']),
        **{k: r.get(k) for k in SCHOOL_COLUMNS},
        'n_leadership': len(r.get('leadership', [])),
        'n_teachers': len(r.get('teachers', [])),
    } for r in raw])
    for col in ('achievements_raw', 'mto_raw'):
        schools[col] = schools[col].map(lambda x: json.dumps(x, ensure_ascii=False) if x else None)
    for col, (low, high) in VALID_RANGES.items():
        schools.loc[~schools[col].between(low, high), col] = None

    # демо-значения шаблона госвеба, которые школы не заменили
    template = pd.Series(False, index=schools.index)
    for col, value in TEMPLATE_ACHIEVEMENTS.items():
        hit = schools[col] == value
        schools.loc[hit, col] = None
        template |= hit
    mto_hits = sum((schools[col] == value).astype(int) for col, value in TEMPLATE_MTO.items())
    mto_template = mto_hits >= 2  # одно совпадение может быть реальным числом
    for col, value in TEMPLATE_MTO.items():
        schools.loc[mto_template & (schools[col] == value), col] = None
    schools['template_values'] = template | mto_template

    info = AddPupils(links.merge(schools, on='gosuslugi_site', how='left')).drop(columns='gosuslugi_site')
    info['scrape_status'] = info['scrape_status'].fillna('not_scraped')
    info.to_csv(SCHOOLS_FILE, index=False)

    people = pd.DataFrame([{'gosuslugi_site': r['host'], **p}
                           for r in raw for p in r.get('leadership', []) + r.get('teachers', [])])
    people = links.merge(people, on='gosuslugi_site', how='inner').drop(columns='gosuslugi_site')
    people.insert(people.columns.get_loc('section'), 'is_director', MarkDirectors(people))
    # ссылки на фото и профили — отдельным файлом, связь по person_id
    people.insert(0, 'person_id', range(1, len(people) + 1))
    people = AddProfiles(people)
    links_cols = ['photo_url', 'profile_url']
    people[['person_id', 'id'] + links_cols].to_csv(PEOPLE_LINKS_FILE, index=False)
    people.drop(columns=links_cols).to_csv(PEOPLE_FILE, index=False)
    log.info(f"Школ: {len(info)} ({info['scrape_status'].value_counts().to_dict()}) -> {SCHOOLS_FILE}; "
             f"людей: {len(people)} -> {PEOPLE_FILE}, {PEOPLE_LINKS_FILE}")


def BuildKgTables():
    raw = ReadRaw(KG_RAW_FILE)
    links = LoadKindergartens()[['id', 'public_name', 'gosuslugi_site']]
    kg = pd.DataFrame([{
        'gosuslugi_site': r['host'],
        'scrape_status': ScrapeStatus(r['status']),
        'region_code': int(GOSWEB_REGION.search(r['host']).group(1)) if GOSWEB_REGION.search(r['host']) else None,
        'address': r.get('address'),
        'inn': r.get('inn') if r.get('requisites_source') == 'table' else None,
        **{k: r.get(k) for k in ['kg_groups', 'kg_area_m2', 'mto_text_length', *KG_FEATURES]},
        'n_leadership': len(r.get('leadership', [])),
        'n_teachers': len(r.get('teachers', [])),
    } for r in raw])
    info = AddPupils(links.merge(kg, on='gosuslugi_site', how='left'), kindergarten=True).drop(columns='gosuslugi_site')
    info['scrape_status'] = info['scrape_status'].fillna('not_scraped')
    info['region_code'] = info['region_code'].astype('Int64')
    info.to_csv(KG_INFO_FILE, index=False)

    people = pd.DataFrame([{'gosuslugi_site': r['host'], **p}
                           for r in raw for p in r.get('leadership', []) + r.get('teachers', [])])
    people = links.merge(people, on='gosuslugi_site', how='inner').drop(columns='gosuslugi_site')
    # заведующий — первый в руководстве с такой должностью
    head = (people['role_group'] == 'leadership') & people['position'].fillna('').str.strip().str.contains(KG_HEAD_POSITION)
    people.insert(people.columns.get_loc('section'), 'is_head',
                  people.index.isin(people[head].groupby('id').head(1).index))
    people.insert(0, 'person_id', range(1, len(people) + 1))
    people = AddProfiles(people)
    links_cols = ['photo_url', 'profile_url']
    people[['person_id', 'id'] + links_cols].to_csv(KG_PEOPLE_LINKS_FILE, index=False)
    people.drop(columns=links_cols).to_csv(KG_PEOPLE_FILE, index=False)
    log.info(f"Детсадов: {len(info)} ({info['scrape_status'].value_counts().to_dict()}) -> {KG_INFO_FILE}; "
             f"людей: {len(people)}, заведующих: {people['is_head'].sum()} -> {KG_PEOPLE_FILE}, {KG_PEOPLE_LINKS_FILE}")


if __name__ == '__main__':
    limit = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else None
    if '--inn' in sys.argv:
        # ИНН с госуслуг для всех учреждений опорного файла; в опорный файл попадает через build_reference.py
        Scrape(limit, ScrapeInnHost, GetAllHosts(), INN_RAW_FILE)
        sys.exit()
    if '--profiles' in sys.argv:
        ScrapeProfiles(limit, test='--test' in sys.argv)
        sys.exit()
    if '--kindergartens' in sys.argv:
        if '--build' not in sys.argv:
            Scrape(limit, ScrapeKgHost, sorted(set(LoadKindergartens()['gosuslugi_site']) - SKIP_HOSTS), KG_RAW_FILE)
        BuildKgTables()
        sys.exit()
    if '--build' not in sys.argv:
        Scrape(limit)
    BuildTables()
