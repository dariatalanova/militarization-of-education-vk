import os
import re
import sys
import gzip
import json
import time
import html
import random
import threading
import concurrent.futures
from html.parser import HTMLParser
from urllib.parse import urlsplit, urljoin
import requests
import pandas as pd


def OpenText(path, mode='r', **kwargs):
    """Текстовый файл; .gz читается и дописывается как сжатый"""
    if path.endswith('.gz'):
        return gzip.open(path, mode + 't', encoding='utf-8', **kwargs)
    return open(path, mode, encoding='utf-8', **kwargs)


# обычные сайты школ и детсадов: раздел «Сведения об образовательной организации» по стандарту Рособрнадзора
# (/sveden/managers, /sveden/employees, …) с микроразметкой itemprop — один формат на всех конструкторах
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
PUBLICS_FILE = os.path.join(DATA_DIR, 'orgs', 'reference_publics.csv')
RAW_FILE = os.path.join(DATA_DIR, 'sites', 'raw', 'sveden_raw.jsonl')
SCHOOLS_FILE = os.path.join(DATA_DIR, 'sites', 'info', 'sveden_school_info.csv')
PEOPLE_FILE = os.path.join(DATA_DIR, 'sites', 'people', 'sveden_people.csv')
LOG_FILE = os.path.join(DATA_DIR, 'logs', 'sveden_errors.log')

INSTITUTION_TYPES = ['school', 'school_kindergarten', 'kindergarten']
# платформы со своими сборщиками и ссылки, которые не являются сайтом школы
SKIP_HOSTS = re.compile(
    r'(?:^|\.)(?:gosuslugi\.ru|mskobr\.ru|edu\.tatar\.ru|tatar\.ru|mail\.ru|vk\.link|vk\.com|vkontakte\.ru|vk\.cc|yandex\.ru|t\.me|'
    r'instagram\.com|taplink\.cc|clck\.ru|ok\.ru|sites\.google\.com|max\.ru|youtube\.com|facebook\.com|'
    r'whatsapp\.com|telegram\.me|dzen\.ru|rutube\.ru|google\.com|disk\.yandex\.ru)$', re.I)
# сюда школы переезжают с собственных сайтов — такие сайты уже собраны get_gosweb.py / get_mskobr.py
COVERED_REDIRECT = re.compile(r'gosuslugi\.ru|mskobr\.ru|edu\.tatar\.ru', re.I)
# так отвечают сайты, закрытые для зарубежных адресов, — их повторяем под VPN
BLOCK_CODES = {401, 403, 418, 451, 'block_page'}
BLOCK_PAGE = re.compile(r'<title>[^<]*(?:403|Доступ запрещ|Forbidden|Сайт заблокирован)', re.I)
# второй проход: сайты без стандартных адресов /sveden/ — ищем раздел по ссылкам с главной
DISCOVER_FILE = os.path.join(DATA_DIR, 'sites', 'raw', 'sveden_discover_raw.jsonl.gz')
DISCOVER_STATUSES = {'no_sveden', 'no_microdata'}
SVED_LINK = re.compile(r'[СC]ведения\s+об?\s+(?:образовательн|ОО\b|организац|учрежд)|^\s*[СC]ведения\s+об\s+ОО', re.I)
SVED_HREF = re.compile(r'sveden|svedenija_ob|svedeniya-ob', re.I)
# разделы внутри «Сведений»: ключ -> текст ссылки
SECTIONS = {
    'staff': re.compile(r'^\s*(?:Руководство|Педагогическ|Педсостав|Руководство\.\s*Педагог)', re.I),
    'objects': re.compile(r'^\s*Материально', re.I),
    'education': re.compile(r'^\s*Образование\s*$', re.I),
    'common': re.compile(r'^\s*Основные\s+сведения', re.I),
}
LINK = re.compile(r'<a\b[^>]*?href\s*=\s*["\']([^"\'#]+)["\'][^>]*>(.*?)</a>', re.I | re.S)
MAX_TEXT = 40000
# директор в тексте страницы без разметки
FIO = re.compile(r'\b([А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?)\s+([А-ЯЁ][а-яё]+)\s+([А-ЯЁ][а-яё]+(?:вна|вич|чна|ична|ьич|оглы|кызы|улы))\b')
HEAD_WORD = re.compile(r'(?<![А-Яа-яё])(?:директор|заведующ\w*|руководитель\s+(?:учреждения|организации|школы))', re.I)
NOT_HEAD = re.compile(r'зам(?:\.|ести\w*)|по\s+(?:учебн|воспит|ахр|ахч|увр|вр\b)|структурн|филиал|библиот|завхоз|'
                      r'хозяйств|кафедр|отдел|секци|кабинет', re.I)
RETRY_STATUSES = {'conn', 'blocked'}
PAGES = ['managers', 'employees', 'education', 'objects', 'common']

WORKERS = 64
RETRY_WORKERS = 16
DELAY = (0.5, 1.5)
REQUEST_TIMEOUT = (10, 40)
RETRY_LIMIT = 2

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 '
                  '(KHTML, like Gecko) Chrome/129.0 Safari/537.36',
    'Accept-Language': 'ru',
}

# элементы-«карточки», внутри которых лежат поля одного человека или объекта
CONTAINERS = {'teachingStaff', 'rucovodstvo', 'rucovodstvoZam', 'rucovodstvoFil'}
VOID_TAGS = {'br', 'img', 'input', 'meta', 'hr', 'link', 'source', 'wbr', 'col', 'area', 'base', 'embed', 'param', 'track'}
SKIP_PROPS = {'copy', 'name', 'url', 'image', 'logo'}
LABEL_TAGS = {'b', 'strong', 'label', 'dt', 'th'}
CHARSET = re.compile(rb'<meta[^>]+charset=["\']?([\w-]+)', re.I)
PLACEHOLDER = re.compile(r'^(?:не\s+указано|нет|отсутствует|не\s+имеет|-+|—|\.)$', re.I)
NUMBER = re.compile(r'\d+(?:[.,]\d+)?')

write_lock = threading.Lock()


def Log(message):
    line = f'[{time.strftime("%H:%M:%S")}] {message}'
    print(line, flush=True)
    with open(LOG_FILE, 'a', encoding='utf-8') as file:
        file.write(line + '\n')


def Clean(text):
    return re.sub(r'\s+', ' ', html.unescape(text or '')).strip()


class Microdata(HTMLParser):
    """Собирает значения itemprop: у каждого поля — ближайшая «карточка»-контейнер, внутри которой оно лежит"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []      # [tag, record|None, in_label]
        self.records = []    # {'prop', 'container', 'text', 'label_text', 'attr'}
        self.next_container = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        prop = (attrs.get('itemprop') or '').strip()
        record = None
        if prop:
            container = next((r['id'] for _, r, _ in reversed(self.stack) if r and r['prop'] in CONTAINERS), None)
            record = {'prop': prop, 'container': container, 'text': [], 'label': [], 'wrapper': False,
                      'attr': attrs.get('content') or attrs.get('href') or ''}
            # поле с вложенными полями — обёртка раздела, её текст дублирует вложенные
            for _, parent, _ in self.stack:
                if parent:
                    parent['wrapper'] = True
            if prop in CONTAINERS:
                self.next_container += 1
                record['id'] = self.next_container
            self.records.append(record)
        if tag in VOID_TAGS:
            if record:
                record['text'] = [record['attr']]
            return
        self.stack.append([tag, record, tag in LABEL_TAGS])

    def handle_endtag(self, tag):
        # битая разметка: закрываем до ближайшего открытого тега с этим именем, лишний закрывающий пропускаем
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        in_label = any(label for _, _, label in self.stack)
        for _, record, _ in self.stack:
            if record and record['prop'] not in CONTAINERS:
                (record['label'] if in_label else record['text']).append(data)

    def Result(self):
        """Плоские поля страницы и список карточек"""
        flat, cards = {}, {}
        for r in self.records:
            if r['prop'] in CONTAINERS:
                cards.setdefault(r['id'], {'_type': r['prop']})
                continue
            if r['wrapper'] or r['prop'] in SKIP_PROPS:
                continue
            # подпись «Общий стаж работы:» внутри самого поля отбрасываем, если кроме неё есть значение
            value = Clean(' '.join(r['text'])) or (Clean(' '.join(r['label'])) if not r['text'] else '') or r['attr']
            if not value:
                continue
            target = cards.setdefault(r['container'], {}) if r['container'] else flat
            target.setdefault(r['prop'], []).append(value[:5000])
        return flat, [c for c in cards.values() if len(c) > 1]


def Decode(r):
    match = CHARSET.search(r.content[:3000])
    encoding = match.group(1).decode() if match else r.encoding
    if not encoding or encoding.lower() == 'iso-8859-1':
        encoding = r.apparent_encoding or 'utf-8'
    try:
        return r.content.decode(encoding, errors='replace')
    except LookupError:
        return r.content.decode('utf-8', errors='replace')


def Get(session, url):
    """(код ответа, итоговый url, html) или (имя ошибки, None, None)"""
    error = None
    for attempt in range(1, RETRY_LIMIT + 1):
        time.sleep(random.uniform(*DELAY))
        try:
            r = session.get(url, timeout=REQUEST_TIMEOUT)
        except requests.exceptions.SSLError:
            # у многих школьных сайтов просроченный сертификат — пробуем по http
            if url.startswith('https://'):
                url = 'http://' + url[len('https://'):]
                continue
            error = 'SSLError'
            continue
        except requests.exceptions.RequestException as e:
            error = type(e).__name__
            # мёртвый домен повторять бессмысленно
            if 'NameResolution' in str(e) or 'Name or service not known' in str(e) or 'nodename nor servname' in str(e):
                return 'DNS', None, None
            continue
        if r.status_code >= 500 and attempt < RETRY_LIMIT:
            time.sleep(3)
            continue
        text = Decode(r) if r.status_code == 200 else None
        # заглушка «403 Доступ запрещён» с кодом 200 (так закрывается от зарубежных адресов obrazovanie33.ru)
        if text and len(text) < 5000 and BLOCK_PAGE.search(text):
            return 'block_page', r.url, None
        return r.status_code, r.url, text
    return error, None, None


def ScrapeSite(session, base):
    result = {'base': base, 'pages': {}}
    for page in PAGES:
        code, final, text = Get(session, f'{base}/sveden/{page}')
        if final and COVERED_REDIRECT.search(urlsplit(final).netloc):
            result['status'] = 'redirect_covered'
            result['redirect'] = final
            return result
        entry = {'code': code}
        if text is not None:
            # редирект на главную вместо страницы раздела — страницы нет
            if '/sveden' not in final.lower():
                entry['code'] = 'redirect_away'
            else:
                entry.update(ParsePage(text))
        result['pages'][page] = entry
        # сайт не отвечает — остальные страницы не трогаем
        if page == PAGES[0] and not isinstance(code, int):
            result['status'] = 'conn' if code != 'DNS' else 'dns'
            return result
    pages = result['pages'].values()
    if any(p.get('flat') or p.get('cards') for p in pages):
        result['status'] = 'ok'
    elif any('size' in p for p in pages):
        result['status'] = 'no_microdata'
    elif all(p['code'] in BLOCK_CODES for p in pages):
        result['status'] = 'blocked'
    else:
        result['status'] = 'no_sveden'
    return result


def PageText(page):
    """Видимый текст страницы без скриптов и стилей"""
    page = re.sub(r'<(script|style|noscript)\b.*?</\1>', ' ', page, flags=re.I | re.S)
    page = re.sub(r'<br\s*/?>|</(?:p|div|li|tr|h\d|td)>', '\n', page, flags=re.I)
    text = html.unescape(re.sub(r'<[^>]+>', ' ', page))
    return '\n'.join(line for line in (re.sub(r'[ \t\xa0]+', ' ', l).strip() for l in text.split('\n')) if line)


def Links(page, url):
    """Ссылки страницы на тот же сайт: (абсолютный url, текст ссылки)"""
    host = urlsplit(url).netloc.lower().removeprefix('www.')
    links = []
    for href, label in LINK.findall(page):
        absolute = urljoin(url, html.unescape(href.strip()))
        if absolute.startswith('http') and urlsplit(absolute).netloc.lower().removeprefix('www.') == host:
            links.append((absolute, Clean(re.sub(r'<[^>]+>', ' ', label))))
    return links


def ParsePage(page):
    entry = {'size': len(page)}
    parser = Microdata()
    try:
        parser.feed(page)
        parser.close()
    except Exception as e:  # noqa: BLE001  html.parser падает на редком мусоре
        entry['parse_error'] = type(e).__name__
    entry['flat'], entry['cards'] = parser.Result()
    return entry


def DiscoverSite(session, base):
    """Главная -> ссылка «Сведения об образовательной организации» -> разделы руководства, педсостава,
    материальной базы. Сохраняем микроразметку, а для руководства и основных сведений — ещё и текст"""
    result = {'base': base, 'pages': {}}
    code, final, main = Get(session, base + '/')
    if main is None:
        result['status'] = 'blocked' if code in BLOCK_CODES else 'conn' if not isinstance(code, int) else 'no_main'
        result['code'] = code
        return result
    if COVERED_REDIRECT.search(urlsplit(final).netloc):
        result['status'] = 'redirect_covered'
        return result
    links = Links(main, final)
    sved = next((u for u, t in links if SVED_LINK.search(t)), None) or next((u for u, t in links if SVED_HREF.search(u)), None)
    if not sved:
        result['status'] = 'no_sved_link'
        return result
    code, final, sved_page = Get(session, sved)
    if sved_page is None:
        result['status'] = 'sved_failed'
        result['code'] = code
        return result
    result['sved_url'] = final
    result['pages']['sved'] = {**ParsePage(sved_page), 'url': final, 'text': PageText(sved_page)[:MAX_TEXT]}
    sublinks = Links(sved_page, final)
    for key, pattern in SECTIONS.items():
        url = next((u for u, t in sublinks if pattern.search(t) and u.rstrip('/') != final.rstrip('/')), None)
        if not url:
            continue
        code, page_url, page = Get(session, url)
        if page is None:
            result['pages'][key] = {'url': url, 'code': code}
            continue
        entry = {**ParsePage(page), 'url': page_url}
        if key in ('staff', 'common'):
            entry['text'] = PageText(page)[:MAX_TEXT]
        result['pages'][key] = entry
    pages = result['pages'].values()
    result['status'] = 'ok' if any(p.get('flat') or p.get('cards') for p in pages) else 'text'
    return result


def SiteBase(site):
    """Корень сайта школы: схема+хост+путь без имени файла (на общих платформах школа живёт в подпапке)"""
    site = str(site).strip()
    if not re.match(r'https?://', site, re.I):
        site = 'https://' + site
    try:
        parts = urlsplit(site)
    except ValueError:
        return None, None
    host = parts.netloc.lower().split('@')[-1].split(':')[0]
    if not host or '.' not in host:
        return None, None
    try:
        host = host.encode('idna').decode() if not host.isascii() else host
    except UnicodeError:
        return None, None
    path = re.sub(r'/[^/]*\.(?:php|html?|aspx?|jsp)$', '', parts.path, flags=re.I).rstrip('/')
    path = re.sub(r'/sveden(?:/.*)?$', '', path, flags=re.I)
    return f'https://{host}{path}', host


def Targets():
    ref = pd.read_csv(PUBLICS_FILE, dtype=str, low_memory=False)
    ref = ref[(ref['site_type'] == 'regular') & ref['institution_type'].isin(INSTITUTION_TYPES)].copy()
    ref[['base', 'host']] = ref['site'].apply(lambda s: pd.Series(SiteBase(s)))
    ref = ref[ref['base'].notna() & ~ref['host'].str.contains(SKIP_HOSTS, na=True)]
    # подпапка нужна только на общих платформах, где на одном хосте много школ; у одиночного сайта путь —
    # это случайная страница (новость, документ), раздел «Сведения» лежит в корне
    paths_per_host = ref.groupby('host')['base'].transform('nunique')
    single = paths_per_host == 1
    ref.loc[single, 'base'] = ref.loc[single, 'base'].str.extract(r'^(https://[^/]+)')[0]
    return ref


def LastStatus(raw_file, attempts=None):
    """Последний статус каждого сайта; attempts (если передан) — сколько раз сайт уже собирали"""
    last_status = {}
    if os.path.exists(raw_file):
        with OpenText(raw_file) as file:
            for line in file:
                try:
                    site = json.loads(line)
                except json.JSONDecodeError:  # строка, оборванная остановкой сбора
                    continue
                last_status[site['base']] = site['status']
                if attempts is not None:
                    attempts[site['base']] = attempts.get(site['base'], 0) + 1
    return last_status


def Scrape(limit=None, retry=False, discover=False):
    """retry: повтор сайтов, которые не ответили или закрыты для зарубежных адресов (запускать под VPN);
    новая запись дописывается в конец и при сборке таблиц заменяет старую.
    discover: второй проход по сайтам без стандартного раздела /sveden/ — поиск раздела по ссылкам"""
    os.makedirs(os.path.dirname(RAW_FILE), exist_ok=True)
    raw_file = DISCOVER_FILE if discover else RAW_FILE
    scrape_site = DiscoverSite if discover else ScrapeSite
    main_status = LastStatus(RAW_FILE)
    attempts = {}
    last_status = LastStatus(raw_file, attempts)
    targets = Targets()
    # школы раньше детсадов
    targets = targets.sort_values('institution_type', key=lambda t: t.map({t: i for i, t in enumerate(INSTITUTION_TYPES)}))
    bases = targets['base'].drop_duplicates().tolist()
    rng = random.Random(7)
    n_schools = targets.loc[targets['institution_type'] != 'kindergarten', 'base'].nunique()
    # вперемешку внутри школ и детсадов, чтобы потоки не били один хостинг подряд
    bases = rng.sample(bases[:n_schools], n_schools) + rng.sample(bases[n_schools:], len(bases) - n_schools)
    if retry:
        todo = [b for b in bases if last_status.get(b) in RETRY_STATUSES]
        # сначала те, что повторяли меньше раз, чтобы после перезапуска не начинать с тех же сайтов
        todo.sort(key=lambda b: attempts[b])
    elif discover:
        todo = [b for b in bases if main_status.get(b) in DISCOVER_STATUSES and b not in last_status]
    else:
        todo = [b for b in bases if b not in last_status]
    done = last_status
    if limit:
        todo = todo[:limit]
    if retry:
        Log(f'Сайтов всего {len(bases)}, на повтор {len(todo)}, из них проверяли только один раз '
            f'{sum(attempts[b] == 1 for b in todo)}')
    else:
        Log(f'Сайтов всего {len(bases)}, уже собрано {len(done)}, в очереди {len(todo)}')

    counts = {}

    def Work(base):
        # своя сессия на каждый сайт и закрытие после: иначе потоки копят открытые соединения со всеми
        # посещёнными хостами и упираются в лимит открытых файлов терминала (256 на macOS)
        with requests.Session() as session:
            session.headers.update(HEADERS)
            try:
                result = scrape_site(session, base)
            except Exception as e:  # noqa: BLE001  один сайт не должен ронять весь прогон
                result = {'base': base, 'status': 'error', 'error': repr(e)[:300], 'pages': {}}
        with write_lock:
            with OpenText(raw_file, 'a') as file:
                file.write(json.dumps(result, ensure_ascii=False) + '\n')
            counts[result['status']] = counts.get(result['status'], 0) + 1
            n = sum(counts.values())
            if n % 200 == 0 or n == len(todo):
                Log(f'{n}/{len(todo)}: ' + ', '.join(f'{k} {v}' for k, v in sorted(counts.items())))

    # при повторе меньше потоков: часть таймаутов — это общий хостинг (uCoz), уставший от параллельных запросов
    with concurrent.futures.ThreadPoolExecutor(RETRY_WORKERS if retry else WORKERS) as pool:
        list(pool.map(Work, todo))
    Log('Сбор закончен')


ROLES = {'rucovodstvo': 'director', 'rucovodstvoZam': 'deputy', 'rucovodstvoFil': 'branch_head', 'teachingStaff': 'teacher'}
PEOPLE_FIELDS = {
    'post': 'position',
    'teachingDiscipline': 'subjects',
    'teachingLevel': 'education_level',
    'employeeQualification': 'specialty',
    'teachingQual': 'qualification',
    'degree': 'degree',
    'academStat': 'academic_title',
    'genExperience': 'total_experience',
    'specExperience': 'specialty_experience',
    'profDevelopment': 'courses',
}
# флаги материальной базы: есть ли непустое поле о библиотеке, спортзале и т.д.
MTO_FLAGS = {
    'purposeLibr': 'has_library',
    'purposeSport': 'has_sport',
    'purposeCab': 'has_classrooms',
    'purposePrac': 'has_practice_rooms',
    'comNet': 'has_internet',
}


def Value(values, sep=' | '):
    """Склеивает значения поля, выбрасывая заглушки «Не указано», «нет» и т.п."""
    seen = []
    for v in values or []:
        v = v.strip(' ;,')
        if v and not PLACEHOLDER.match(v) and v not in seen:
            seen.append(v)
    return sep.join(seen) or None


def Years(values):
    """Стаж: первое число в поле («25», «25 лет», «25 л. 3 мес.»)"""
    match = NUMBER.search(Value(values) or '')
    if not match:
        return None
    years = float(match.group().replace(',', '.'))
    return years if years < 70 else None


def People(site):
    """Люди сайта: карточки руководства и педсостава; один человек на обеих страницах склеивается по ФИО"""
    people = {}
    for page in ('managers', 'employees'):
        entry = site['pages'].get(page, {})
        cards = [c for c in entry.get('cards') or [] if c.get('fio')]
        flat = entry.get('flat') or {}
        # без карточек-контейнеров ФИО и должности лежат параллельными списками
        if not cards and flat.get('fio') and len(flat['fio']) == len(flat.get('post', [])):
            role = 'director' if page == 'managers' else 'teacher'
            cards = [{'_type': None, 'fio': [f], 'post': [p], '_role': role} for f, p in zip(flat['fio'], flat['post'])]
        for card in cards:
            fio = Value(card['fio'][:1])
            if not fio or len(fio) > 80:
                continue
            role = card.get('_role') or ROLES.get(card.get('_type'), 'teacher')
            person = people.setdefault(fio.lower().replace('ё', 'е'), {'fio': fio, 'roles': []})
            if role not in person['roles']:
                person['roles'].append(role)
            for prop, column in PEOPLE_FIELDS.items():
                if person.get(column) is None:
                    person[column] = Value(card.get(prop), sep='\n' if prop == 'profDevelopment' else ' | ')
    rows = []
    for person in people.values():
        roles = person.pop('roles')
        # руководитель, который ещё и ведёт уроки, — по главной роли
        person['role'] = next(r for r in ('director', 'deputy', 'branch_head', 'teacher') if r in roles)
        person['is_head'] = person['role'] == 'director' and bool(re.search(r'директор|заведующ|начальник|ректор', person.get('position') or '', re.I)) \
            and not re.search(r'замест|зам\.', person.get('position') or '', re.I)
        person['total_experience'] = Years([person['total_experience']] if person['total_experience'] else [])
        person['specialty_experience'] = Years([person['specialty_experience']] if person['specialty_experience'] else [])
        rows.append(person)
    return rows


MAX_PUPILS = 5000


def Pupils(site):
    """Численность обучающихся: в таблице есть строка «всего» и строки по уровням — берём максимум"""
    values = (site['pages'].get('education', {}).get('flat') or {}).get('numberAll', [])
    numbers = [int(m.group()) for v in values if (m := re.fullmatch(r'\s*(\d{1,5})\s*', v.replace(' ', '')))]
    # больше 5000 — это не одна школа (сумма по району, опечатка)
    numbers = [n for n in numbers if n <= MAX_PUPILS]
    return max(numbers) if numbers else None


def TextDirector(text):
    """ФИО рядом со словом «директор»/«заведующий» в той же или соседней строке; заместители не в счёт"""
    lines = (text or '').split('\n')
    for i, line in enumerate(lines):
        for match in HEAD_WORD.finditer(line):
            if NOT_HEAD.search(line[max(0, match.start() - 40):match.end() + 30]):
                continue
            for candidate in [line] + lines[i + 1:i + 3] + lines[max(0, i - 2):i][::-1]:
                fio = FIO.search(candidate)
                if fio:
                    return ' '.join(fio.groups())
    return None


def ReadRaw(raw_file):
    sites = {}
    if os.path.exists(raw_file):
        with OpenText(raw_file) as file:
            for line in file:
                try:
                    site = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sites[site['base']] = site
    return sites


def DiscoveredSite(found):
    """Запись второго прохода в формате основного: раздел руководства читается как страница managers;
    если разметки нет, директор — из текста"""
    pages = found['pages']
    site = {'status': 'discover_' + found['status'],
            'pages': {'managers': pages.get('staff', {}), 'education': pages.get('education', {}),
                      'objects': pages.get('objects', {}), 'common': pages.get('common', {})}}
    texts = [pages.get(key, {}).get('text') for key in ('staff', 'common', 'sved')]
    site['text_director'] = next((d for d in map(TextDirector, texts) if d), None)
    return site


def Build():
    ref = Targets()
    sites = ReadRaw(RAW_FILE)
    for base, found in ReadRaw(DISCOVER_FILE).items():
        if sites.get(base, {}).get('status') != 'ok':
            sites[base] = DiscoveredSite(found)

    school_rows, people_rows = [], []
    for base, site in sites.items():
        people = People(site)
        if site.get('text_director') and not any(p['is_head'] for p in people):
            people.append({'fio': site['text_director'], 'role': 'director', 'is_head': True,
                           **{column: None for column in PEOPLE_FIELDS.values()}})
        common = site['pages'].get('common', {}).get('flat') or {}
        objects = site['pages'].get('objects', {}).get('flat') or {}
        head = next((p for p in people if p['is_head']), None) or next((p for p in people if p['role'] == 'director'), None)
        row = {
            'base': base,
            'scrape_status': site['status'],
            'full_name': Value(common.get('fullName', [])[:1]),
            'reg_date': Value(common.get('regDate', [])[:1]),
            'address': Value(common.get('address', [])[:1]),
            'director': head['fio'] if head else None,
            'director_position': head.get('position') if head else None,
            'n_people': len(people),
            'n_teachers': sum(p['role'] == 'teacher' or bool(p.get('subjects')) for p in people),
            'pupils': Pupils(site),
        }
        for prop, column in MTO_FLAGS.items():
            row[column] = bool(Value(objects.get(prop))) if objects else None
        school_rows.append(row)
        for person in people:
            people_rows.append({'base': base, **person})

    publics = ref[['id', 'public_name', 'base']].drop_duplicates()
    schools = publics.merge(pd.DataFrame(school_rows), on='base', how='inner')
    people = publics.merge(pd.DataFrame(people_rows), on='base', how='inner')
    schools.drop(columns='base').to_csv(SCHOOLS_FILE, index=False)
    people_columns = ['id', 'public_name', 'fio', 'role', 'is_head', *PEOPLE_FIELDS.values()]
    people[people_columns].to_csv(PEOPLE_FILE, index=False)
    Log(f'{SCHOOLS_FILE}: {len(schools)} пабликов; статусы: {schools["scrape_status"].value_counts().to_dict()}')
    Log(f'{PEOPLE_FILE}: {len(people)} человек, руководителей {int(people["is_head"].sum())}')


if __name__ == '__main__':
    if '--build' in sys.argv:
        Build()
    else:
        Scrape(limit=60 if '--test' in sys.argv else None, retry='--retry' in sys.argv, discover='--discover' in sys.argv)
