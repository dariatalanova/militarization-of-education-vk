import os
import re
import sys
import csv
import gzip
import json
import time
import html
import random
import threading
import concurrent.futures
from html.parser import HTMLParser
from urllib.parse import urlsplit, urljoin, unquote
import requests
import pandas as pd
from dotenv import load_dotenv

# каталог документов на сайтах школ: учебные планы, календарные графики, расписания, меню, ГИА и всё остальное.
# Файлы не скачиваем — собираем ссылки, тип документа и учебный год определяем по тексту ссылки, имени файла,
# микроразметке itemprop (стандарт Рособрнадзора) и заголовку раздела, где лежит ссылка.
#
# Обход сайта: главная + стандартные адреса разделов («Сведения» /sveden/…, госвеб, /food/ с меню)
# -> страницы, ссылки на которые похожи на документы/расписание/питание/ГИА (до MAX_DEPTH, не больше MAX_PAGES).
#
# Запуск:  python3.11 scripts/scraping-sites/get_documents.py [--test]   сбор (дописывает в raw, можно прерывать)
#          python3.11 scripts/scraping-sites/get_documents.py --retry    повтор сайтов, которые не ответили
#          python3.11 scripts/scraping-sites/get_documents.py --gosweb   сайты госвеба (*.gosuslugi.ru) — отдельно, медленно:
#                госуслуги банят IP за частые запросы (3 потока, пауза 1–2 с, при серии отказов — перерыв)
#          python3.11 scripts/scraping-sites/get_documents.py --build    таблица документов
# Прокси (российский IP) — только для сайтов, которые не открылись напрямую; сначала Outline, потом DataImpulse:
#   Outline: ключ proxy=ss://... в .env, перед сбором запустить scripts/scraping-sites/ss_local.py (127.0.0.1:1080);
#   DataImpulse: PROXY_URL=socks5h://... в .env, платный за трафик — не больше PAID_BUDGET_GB

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from get_sveden import Decode, SiteBase, BLOCK_PAGE, BLOCK_CODES  # noqa: E402

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '.env'))

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
PUBLICS_FILE = os.path.join(DATA_DIR, 'orgs', 'reference_publics.csv')
SVEDEN_RAW_FILE = os.path.join(DATA_DIR, 'sites', 'raw', 'sveden_raw.jsonl')
RAW_FILE = os.path.join(DATA_DIR, 'sites', 'documents', 'documents_raw.jsonl.gz')
DOCS_FILE = os.path.join(DATA_DIR, 'sites', 'documents', 'school_documents.csv.gz')
SITES_FILE = os.path.join(DATA_DIR, 'sites', 'documents', 'school_documents_sites.csv')
LOG_FILE = os.path.join(DATA_DIR, 'logs', 'documents_errors.log')

INSTITUTION_TYPES = ['school', 'school_kindergarten']
SITE_TYPES = ['regular', 'gosuslugi']
# соцсети, конструкторы-визитки и прочее, что не является сайтом школы
SKIP_HOSTS = re.compile(
    r'(?:^|\.)(?:mail\.ru|vk\.link|vk\.com|vkontakte\.ru|vk\.cc|yandex\.ru|t\.me|instagram\.com|taplink\.cc|clck\.ru|'
    r'ok\.ru|sites\.google\.com|max\.ru|youtube\.com|facebook\.com|whatsapp\.com|telegram\.me|dzen\.ru|rutube\.ru|'
    r'google\.com|disk\.yandex\.ru)$', re.I)

OUTLINE_URL = os.getenv('OUTLINE_URL', 'socks5h://127.0.0.1:1080')
PAID_URL = os.getenv('PROXY_URL')
PAID_BUDGET_GB = float(os.getenv('PAID_BUDGET_GB', 4))
traffic = {'outline': 0, 'paid': 0}


def OutlineUp():
    import socket
    parts = urlsplit(OUTLINE_URL)
    try:
        socket.create_connection((parts.hostname, parts.port), timeout=2).close()
        return True
    except OSError:
        return False


def ProxyOrder():
    """Прокси для сайта, не открывшегося напрямую: сначала Outline (безлимитный), платный — только запасной"""
    available = []
    if OUTLINE_ON:
        available.append('outline')
    if PAID_URL and traffic['paid'] < PAID_BUDGET_GB * 1e9:
        available.append('paid')
    return available


PROXY_URLS = {'outline': OUTLINE_URL, 'paid': PAID_URL}
OUTLINE_ON = False

WORKERS = 48
RETRY_WORKERS = 16
DELAY = (0.3, 0.8)
REQUEST_TIMEOUT = (10, 30)
RETRY_LIMIT = 2
MAX_HTML = 5_000_000
MAX_PAGES = 30
MAX_PAGES_GOSWEB = 15  # страницы госвеба тяжёлые (0.5–1 МБ), документы почти все в стандартных разделах
MAX_DEPTH = 2
RETRY_STATUSES = {'conn', 'blocked', 'dns'}
GOSWEB_WORKERS = 3
GOSWEB_DELAY = (1.0, 2.0)
GOSWEB_FAILS_TO_PAUSE = 4   # столько сайтов подряд не открылось — похоже на бан, перерыв
GOSWEB_PAUSE = 1800
gosweb_state = {'fails': 0, 'resume_at': 0.0}

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 '
                  '(KHTML, like Gecko) Chrome/129.0 Safari/537.36',
    'Accept-Language': 'ru',
}

# стандартные адреса разделов, которые проверяем всегда, даже если на них нет ссылки с главной
SEED_PATHS = ['/sveden/education', '/sveden/document', '/sveden/eduStandarts', '/sveden/catering', '/food/']
GOSWEB_SEED_PATHS = [
    '/svedeniya-ob-obrazovatelnoy-organizatsii/obrazovanie/',
    '/svedeniya-ob-obrazovatelnoy-organizatsii/dokumenty/',
    '/svedeniya-ob-obrazovatelnoy-organizatsii/organizatsiya-pitaniya/',
    '/food/',
]
GOSWEB = re.compile(r'gosuslugi\.ru$', re.I)

# расширения и адреса, по которым ссылка — это файл
DOC_EXT = re.compile(r'\.(pdf|docx?|xlsx?|xlsm|odt|ods|odp|rtf|pptx?|ppsx?|zip|rar|7z|txt|csv|djvu?)$', re.I)
IMG_EXT = re.compile(r'\.(jpe?g|png|gif|tiff?|webp|bmp)$', re.I)
DOC_URL = re.compile(
    r'/download\b|/files?/|getfile|file_download|attachment|/upload/|/docs?/|/documents?/|'
    r'docs\.google\.com|drive\.google\.com|disk\.yandex|yadi\.sk|cloud\.mail\.ru', re.I)
SKIP_EXT = re.compile(r'\.(css|js|ico|svg|woff2?|ttf|eot|mp3|mp4|avi|mov|xml|rss|json)$', re.I)
# страницы, по которым идём дальше: текст ссылки или адрес похожи на раздел с документами
FOLLOW_TEXT = re.compile(
    r'сведения\s+об|документ|образовани|учебн|расписани|питани|меню|\bгиа\b|\bогэ\b|\bегэ\b|\bвпр\b|экзамен|'
    r'аттестац|календар|воспитательн|внеурочн|график|методическ|выпускник|итоговое\s+собеседование|итоговое\s+сочинение|'
    r'обучающимся|ученикам|родителям', re.I)
FOLLOW_URL = re.compile(
    r'sveden|svedeniya|dokument|document|docs|obrazovan|education|uchebn|raspisan|schedule|pitan|food|menu|'
    r'\bgia\b|gia[-_/]|\bege\b|\boge\b|ekzamen|exam|attestac|kalendar|calendar-?plan|grafik|vospitat|vneuroch|vpr\b|'
    r'metodich|metodrek|metod[-_]?rekom',
    re.I)
NO_FOLLOW = re.compile(r'news|novost|novosti|gallery|galere|foto|photo|blog|forum|guestbook|/login|/auth|'
                       r'mailto:|tel:|javascript:|\?print|/search|/rss|/tag/|/tags/|/archive/\d|page=\d{2,}', re.I)
FILE_SCHEMES = ('http://', 'https://')

write_lock = threading.Lock()


def Log(message):
    line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {message}'
    print(line, flush=True)
    with open(LOG_FILE, 'a', encoding='utf-8') as file:
        file.write(line + '\n')


def OpenText(path, mode='r', **kwargs):
    """Текстовый файл; .gz читается и дописывается как сжатый"""
    if path.endswith('.gz'):
        return gzip.open(path, mode + 't', encoding='utf-8', **kwargs)
    return open(path, mode, encoding='utf-8', **kwargs)


def Clean(text):
    return re.sub(r'\s+', ' ', html.unescape(text or '')).strip()


class LinkParser(HTMLParser):
    """Все ссылки страницы с контекстом: itemprop ссылки или ближайшего предка, последний заголовок,
    текст перед ссылкой (в таблицах документов текст ссылки часто просто «скачать»)"""
    VOID = {'br', 'img', 'input', 'meta', 'hr', 'link', 'source', 'wbr', 'col', 'area', 'base', 'embed', 'param', 'track'}
    HEADINGS = {'h1', 'h2', 'h3', 'h4', 'h5', 'h6'}
    SKIP = {'script', 'style', 'noscript'}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []  # (tag, itemprop)
        self.links = []
        self.anchor = None
        self.heading = None
        self.heading_text = ''
        self.last_heading = ''
        self.recent = ''
        self.title = ''
        self.in_title = False
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in self.SKIP:
            self.skip += 1
            return
        if tag == 'title':
            self.in_title = True
        if tag in self.HEADINGS:
            self.heading, self.heading_text = tag, ''
        if tag in ('tr', 'li', 'p') and len(self.recent) > 300:
            self.recent = self.recent[-300:]
        if tag == 'a' and attrs.get('href'):
            self.anchor = {'href': attrs['href'].strip(), 'text': '', 'title': attrs.get('title') or '',
                           'itemprop': attrs.get('itemprop') or next((p for _, p in reversed(self.stack) if p), None),
                           'heading': self.last_heading, 'before': self.recent[-200:]}
        if tag not in self.VOID:
            self.stack.append((tag, attrs.get('itemprop')))

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
            return
        if tag == 'title':
            self.in_title = False
        if tag == self.heading:
            self.last_heading = Clean(self.heading_text)[:200]
            self.heading = None
        if tag == 'a' and self.anchor is not None:
            self.anchor['text'] = Clean(self.anchor['text'])[:300]
            self.anchor['before'] = Clean(self.anchor['before'])
            self.links.append(self.anchor)
            self.anchor = None
        for i in range(len(self.stack) - 1, max(-1, len(self.stack) - 30), -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        if self.skip:
            return
        if self.in_title:
            self.title += data
        if self.heading:
            self.heading_text += data
        if self.anchor is not None:
            self.anchor['text'] += data
        else:
            self.recent = (self.recent + ' ' + data)[-600:]


def Get(session, url):
    """(код, итоговый url, html). Файлы и не-html не читаем: код 'file'"""
    error = None
    for attempt in range(1, RETRY_LIMIT + 1):
        time.sleep(random.uniform(*(GOSWEB_DELAY if GOSWEB.search(Host(url)) else DELAY)))
        try:
            with session.get(url, timeout=REQUEST_TIMEOUT, stream=True) as r:
                ctype = r.headers.get('Content-Type', '')
                if r.status_code == 200 and ctype and 'html' not in ctype.lower():
                    return 'file', r.url, None
                if r.status_code >= 500 and attempt < RETRY_LIMIT:
                    time.sleep(3)
                    continue
                if r.status_code != 200:
                    return r.status_code, r.url, None
                content = r.raw.read(MAX_HTML, decode_content=True)
                r._content = content
                proxy = getattr(session, 'proxy_name', None)
                if proxy:
                    size = len(content) + 2000  # + заголовки и TLS
                    traffic[proxy] += size
                    session.proxy_bytes = getattr(session, 'proxy_bytes', 0) + size
                text = Decode(r)
                if len(text) < 5000 and BLOCK_PAGE.search(text):
                    return 'block_page', r.url, None
                return 200, r.url, text
        except requests.exceptions.SSLError:
            if url.startswith('https://'):
                url = 'http://' + url[len('https://'):]
                continue
            error = 'SSLError'
        except requests.exceptions.RequestException as e:
            error = type(e).__name__
            if 'NameResolution' in str(e) or 'nodename nor servname' in str(e) or 'Name or service not known' in str(e):
                return 'DNS', None, None
    return error, None, None


def Host(url):
    return urlsplit(url).netloc.lower().split(':')[0].removeprefix('www.')


def IsDocument(url, link):
    path = unquote(urlsplit(url).path)
    if SKIP_EXT.search(path):
        return False
    if DOC_EXT.search(path):
        return True
    if IMG_EXT.search(path):
        # картинки — только явные сканы документов, иначе это оформление и фотогалереи
        return bool(link['itemprop'] or FOLLOW_TEXT.search(link['text'] + ' ' + link['title']))
    return bool(DOC_URL.search(url)) and not path.endswith(('.html', '.htm', '.php', '/'))


def ScrapeSite(session, base):
    result = {'base': base, 'pages': [], 'docs': []}
    code, final, main = Get(session, base + '/')
    # прокси — только для сайтов, закрытых для зарубежных адресов или не ответивших напрямую
    # ошибка DNS тоже повод: домены госвеба (*.gosuslugi.ru) не резолвятся из-за рубежа; платный прокси на них
    # не тратим — по-настоящему мёртвых доменов среди них много
    if main is None:
        order = ProxyOrder() if code != 'DNS' else [p for p in ('outline',) if OUTLINE_ON]
        for proxy in order:
            session.proxies.update({'http': PROXY_URLS[proxy], 'https': PROXY_URLS[proxy]})
            session.proxy_name = proxy
            result['proxy'] = proxy
            code, final, main = Get(session, base + '/')
            if main is not None:
                break
        else:
            session.proxies.clear()
    if main is None:
        result['status'] = 'dns' if code == 'DNS' else 'blocked' if code in BLOCK_CODES else \
            'conn' if not isinstance(code, int) else 'no_main'
        result['code'] = code
        return result
    result['final'] = final
    root = final if final.endswith('/') else final.rsplit('/', 1)[0] + '/'
    if urlsplit(base).path.strip('/'):  # школа в подпапке общей платформы
        root = base + '/'
    host = Host(final)
    seeds = GOSWEB_SEED_PATHS if GOSWEB.search(host) else SEED_PATHS
    origin = f'{urlsplit(final).scheme}://{urlsplit(final).netloc}'
    prefix = urlsplit(root).path if urlsplit(base).path.strip('/') else ''
    queue = [(origin + prefix.rstrip('/') + p, 0, 'seed') for p in seeds]
    seen_pages = {final.rstrip('/'), base.rstrip('/')}
    seen_docs = set()

    def Harvest(url, page, depth):
        parser = LinkParser()
        try:
            parser.feed(page)
            parser.close()
        except Exception:  # noqa: BLE001
            pass
        n_docs = 0
        for link in parser.links:
            href = html.unescape(link['href'])
            if href.startswith(('#', 'mailto:', 'tel:', 'javascript:')):
                continue
            absolute = urljoin(url, href).split('#')[0]
            if not absolute.startswith(FILE_SCHEMES):
                continue
            external = Host(absolute) != host
            if IsDocument(absolute, link):
                if absolute not in seen_docs:
                    seen_docs.add(absolute)
                    n_docs += 1
                    result['docs'].append({'url': absolute, 'page': url, 'text': link['text'], 'title': link['title'],
                                           'itemprop': link['itemprop'], 'heading': link['heading'],
                                           'before': link['before'], 'page_title': Clean(parser.title)[:200]})
                continue
            if external or depth >= MAX_DEPTH or NO_FOLLOW.search(absolute):
                continue
            if prefix and not urlsplit(absolute).path.startswith(prefix):
                continue
            key = absolute.rstrip('/')
            if key in seen_pages:
                continue
            label = link['text'] + ' ' + link['title']
            if FOLLOW_TEXT.search(label) or FOLLOW_URL.search(unquote(urlsplit(absolute).path)):
                seen_pages.add(key)
                queue.append((absolute, depth + 1, link['text'][:100]))
        return n_docs, Clean(parser.title)[:200]

    n, title = Harvest(final, main, 0)
    result['pages'].append({'url': final, 'code': 200, 'depth': 0, 'via': 'main', 'docs': n, 'title': title})
    # сначала стандартные разделы, потом найденное по ссылкам — в порядке глубины
    max_pages = MAX_PAGES_GOSWEB if GOSWEB.search(host) else MAX_PAGES
    while queue and len(result['pages']) < max_pages:
        queue.sort(key=lambda q: q[1])
        url, depth, via = queue.pop(0)
        seen_pages.add(url.rstrip('/'))
        code, page_url, page = Get(session, url)
        entry = {'url': url, 'code': code, 'depth': depth, 'via': via}
        if page is not None and page_url and Host(page_url) == host:
            # редирект на главную вместо несуществующего раздела
            if page_url.rstrip('/') in (final.rstrip('/'), origin) and url.rstrip('/') != page_url.rstrip('/'):
                entry['code'] = 'redirect_main'
            else:
                entry['docs'], entry['title'] = Harvest(page_url, page, depth)
                if page_url != url:
                    entry['final'] = page_url
        result['pages'].append(entry)
    result['status'] = 'ok' if result['docs'] else 'no_docs'
    if getattr(session, 'proxy_bytes', 0):
        result['proxy_bytes'] = session.proxy_bytes
    return result


def Targets():
    ref = pd.read_csv(PUBLICS_FILE, dtype=str, low_memory=False)
    ref = ref[ref['site_type'].isin(SITE_TYPES) & ref['institution_type'].isin(INSTITUTION_TYPES)].copy()
    ref[['base', 'host']] = ref['site'].apply(lambda s: pd.Series(SiteBase(s)))
    ref = ref[ref['base'].notna() & ~ref['host'].str.contains(SKIP_HOSTS, na=True)]
    # подпапка нужна только на общих платформах (edu.tatar.ru/район/школа); у одиночного сайта путь — случайная страница
    paths_per_host = ref.groupby('host')['base'].transform('nunique')
    single = paths_per_host == 1
    ref.loc[single, 'base'] = ref.loc[single, 'base'].str.extract(r'^(https://[^/]+)')[0]
    return ref


def DeadBases():
    """Сайты, у которых при сборе «Сведений» не нашлось DNS-записи, — их не обходим"""
    dead = {}
    if os.path.exists(SVEDEN_RAW_FILE):
        with OpenText(SVEDEN_RAW_FILE) as file:
            for line in file:
                try:
                    site = json.loads(line)
                except json.JSONDecodeError:
                    continue
                dead[site['base']] = site.get('status') == 'dns'
    return {b for b, d in dead.items() if d}


def LastStatus():
    status, attempts = {}, {}
    if os.path.exists(RAW_FILE):
        with OpenText(RAW_FILE) as file:
            for line in file:
                try:
                    site = json.loads(line)
                except json.JSONDecodeError:
                    continue
                status[site['base']] = site['status']
                attempts[site['base']] = attempts.get(site['base'], 0) + 1
                # трафик прошлых запусков — чтобы лимит платного прокси действовал на весь сбор
                if site.get('proxy') in traffic:
                    traffic[site['proxy']] += site.get('proxy_bytes', 0)
    return status, attempts


def Scrape(limit=None, retry=False, gosweb=False):
    global OUTLINE_ON
    os.makedirs(os.path.dirname(RAW_FILE), exist_ok=True)
    OUTLINE_ON = OutlineUp()
    Log(f'Прокси: Outline {"работает" if OUTLINE_ON else "не запущен (ss_local.py)"}, '
        f'DataImpulse {"есть, лимит " + str(PAID_BUDGET_GB) + " ГБ" if PAID_URL else "нет"}')
    targets = Targets()
    bases = targets['base'].drop_duplicates().tolist()
    dead = DeadBases()
    bases = [b for b in bases if b not in dead and bool(GOSWEB.search(Host(b))) == gosweb]
    # вперемешку, чтобы потоки не били один хостинг подряд
    bases = random.Random(7).sample(bases, len(bases))
    status, attempts = LastStatus()
    if retry or gosweb:
        retry_todo = sorted((b for b in bases if status.get(b) in RETRY_STATUSES), key=lambda b: attempts[b])
        todo = retry_todo if retry else [b for b in bases if b not in status] + retry_todo
    else:
        todo = [b for b in bases if b not in status]
    if limit:
        todo = todo[:limit]
    Log(f'Сайтов школ {len(bases)} (без {len(dead)} мёртвых по DNS), собрано {len(status)}, в очереди {len(todo)}')

    counts = {}
    started = time.time()

    def Work(base):
        if gosweb:
            while time.time() < gosweb_state['resume_at']:
                time.sleep(10)
        with requests.Session() as session:
            session.headers.update(HEADERS)
            try:
                result = ScrapeSite(session, base)
            except Exception as e:  # noqa: BLE001
                result = {'base': base, 'status': 'error', 'error': repr(e)[:300], 'pages': [], 'docs': []}
        if gosweb:
            with write_lock:
                gosweb_state['fails'] = gosweb_state['fails'] + 1 if result['status'] in RETRY_STATUSES else 0
                if gosweb_state['fails'] >= GOSWEB_FAILS_TO_PAUSE and time.time() >= gosweb_state['resume_at']:
                    Log(f'Госвеб: {gosweb_state["fails"]} сайтов подряд не открылись — перерыв {GOSWEB_PAUSE // 60} мин')
                    gosweb_state['resume_at'] = time.time() + GOSWEB_PAUSE
                    gosweb_state['fails'] = 0
        with write_lock:
            with OpenText(RAW_FILE, 'a') as file:
                file.write(json.dumps(result, ensure_ascii=False) + '\n')
            counts[result['status']] = counts.get(result['status'], 0) + 1
            n = sum(counts.values())
            if n % 200 == 0 or n == len(todo):
                rate = n / (time.time() - started) * 3600
                Log(f'{n}/{len(todo)} ({rate:.0f} сайтов/ч): ' + ', '.join(f'{k} {v}' for k, v in sorted(counts.items()))
                    + f'; трафик прокси: Outline {traffic["outline"] / 1e9:.2f} ГБ, DataImpulse {traffic["paid"] / 1e9:.2f} ГБ')

    workers = GOSWEB_WORKERS if gosweb else RETRY_WORKERS if retry else WORKERS
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        list(pool.map(Work, todo))
    Log('Сбор закончен')


# ---------- классификация ----------

# itemprop стандарта Рособрнадзора (раздел «Образование» и «Документы»)
ITEMPROP_TYPES = {
    'educationPlan': 'учебный план',
    'educationShedule': 'календарный учебный график',
    'educationSchedule': 'календарный учебный график',
    'educationRpd': 'рабочие программы',
    'educationAnnotation': 'рабочие программы',
    'opMain': 'образовательная программа',
    'methodology': 'методические рекомендации',
    'eduPr': 'практика',
    'eduPrac': 'практика',
    'ustavDocLink': 'устав',
    'licenseDocLink': 'лицензия',
    'accreditationDocLink': 'аккредитация',
    'localActStud': 'локальные акты',
    'localActOrder': 'локальные акты',
    'localActCollec': 'локальные акты',
    'reportEduDocLink': 'отчет о самообследовании',
    'prescriptionDocLink': 'предписания',
    'paidEduDocLink': 'платные услуги',
    'paidEduContractDocLink': 'платные услуги',
    'paidEduCostDocLink': 'платные услуги',
    'finPlanDocLink': 'финансы',
    'meals': 'питание',
}
# порядок важен: первое совпадение побеждает
TYPE_RULES = [
    ('меню (ежедневное)', None, re.compile(r'(?:^|/)20\d\d-\d\d-\d\d(?:-[\w]+)?\.xlsx?$', re.I)),
    ('меню (типовое)', re.compile(r'типов\w*\s+меню|примерн\w*\s+(?:\w+\s+)?меню|цикличн\w*\s+меню|перспективн\w*\s+меню|'
                                  r'\d+-?дневн\w*\s+меню', re.I), re.compile(r'(?:^|/)tm20\d\d', re.I)),
    ('питание (калории, кормящие)', None, re.compile(r'(?:^|/)(?:kp20\d\d|findex)\.xlsx?$', re.I)),
    ('методические рекомендации', re.compile(r'методическ\w*\s+(?:\w+\s+)?рекомендац|метод\.?\s*рекомендац|'
                                             r'методическ\w*\s+(?:письм|указани|пособи|материал)', re.I),
     re.compile(r'metod\w*[-_ ]?rekomend|metodrek|\bmr[-_]', re.I)),
    ('план воспитательной работы', re.compile(r'план\w*\s+(?:\w+\s+){0,3}воспитательн|воспитательн\w*\s+работ\w*\s+(?:на|план)|'
                                              r'календарн\w*\s+план\w*\s+воспит|программ\w*\s+воспитани|'
                                              r'рабоч\w*\s+программ\w*\s+воспитани', re.I),
     re.compile(r'vospit|kpvr|plan_?vr\b', re.I)),
    ('план внеурочной деятельности', re.compile(r'план\w*\s+(?:\w+\s+){0,2}внеурочн', re.I), re.compile(r'vneuroch', re.I)),
    ('календарный учебный график', re.compile(r'календарн\w*\s+(?:учебн\w*\s+)?график|годов\w*\s+календарн|\bКУГ\b|'
                                              r'учебн\w*\s+календарн', re.I),
     re.compile(r'kalendar\w*[-_ ]?(?:uchebn|grafik)|kug\b|kalendarnyy?_grafik', re.I)),
    ('учебный план', re.compile(r'учебн\w*\s+план|\bуп\b\s+(?:ноо|ооо|соо)', re.I),
     re.compile(r'uchebn\w*[-_ ]?plan|uch_?plan|uchplan', re.I)),
    ('расписание ГИА/экзаменов', re.compile(r'расписани\w*\s+(?:\w+\s+){0,3}(?:гиа|огэ|егэ|экзамен|впр|итогов|промежуточн|консультац)', re.I), None),
    ('расписание звонков', re.compile(r'расписани\w*\s+звонк|режим\w*\s+(?:занятий|работы)', re.I),
     re.compile(r'raspisanie[-_ ]?zvonk|zvonki', re.I)),
    ('расписание внеурочки/кружков', re.compile(r'расписани\w*\s+(?:\w+\s+){0,2}(?:внеурочн|кружк|секци|дополнительн|допобр|занятий\s+доп)', re.I),
     re.compile(r'raspisanie[-_ ]?(?:vd|vneuroch|kruzhk|dop|sekci)', re.I)),
    ('расписание уроков', re.compile(r'расписани|расп\.\s*урок', re.I), re.compile(r'raspisan|rasp_?uro|schedule', re.I)),
    ('ГИА/ОГЭ/ЕГЭ', re.compile(r'\bгиа\b|\bогэ\b|\bегэ\b|\bгвэ\b|экзамен|итогов\w*\s+аттестац|итогов\w*\s+собеседовани|'
                                 r'итогов\w*\s+сочинени', re.I), re.compile(r'\bgia\b|gia[-_]|\boge\b|\bege\b|ekzamen', re.I)),
    ('ВПР/промежуточная аттестация', re.compile(r'\bвпр\b|промежуточн\w*\s+аттестац|всероссийск\w*\s+проверочн', re.I),
     re.compile(r'\bvpr\b|vpr[-_]', re.I)),
    ('рабочие программы', re.compile(r'рабоч\w*\s+программ|аннотаци|\bРП\b', re.I),
     re.compile(r'raboch\w*[-_ ]?program|\brp[-_]|annotats', re.I)),
    ('образовательная программа', re.compile(r'образовательн\w*\s+программ|\bООП\b|\bАООП\b|\bОП\s+(?:НОО|ООО|СОО)', re.I),
     re.compile(r'\boop\b|oop[-_]|aoop', re.I)),
    ('меню', re.compile(r'\bменю\b', re.I), re.compile(r'menu|/food/', re.I)),
    ('питание', re.compile(r'питани|столов|пищеблок|рацион', re.I), re.compile(r'pitan', re.I)),
    ('устав', re.compile(r'\bустав\b|устава\b', re.I), re.compile(r'ustav', re.I)),
    ('лицензия', re.compile(r'лицензи', re.I), re.compile(r'licenz|licens', re.I)),
    ('аккредитация', re.compile(r'аккредитац', re.I), None),
    ('отчет о самообследовании', re.compile(r'самообследовани|самоанализ|публичн\w*\s+доклад', re.I), re.compile(r'samoobsl', re.I)),
    ('финансы', re.compile(r'\bпфхд\b|план\w*\s+финансово|муниципальн\w*\s+задани|государственн\w*\s+задани|смет|'
                           r'финансов|бюджет', re.I), re.compile(r'pfhd|fhd', re.I)),
    ('предписания', re.compile(r'предписани|проверк|акт\w*\s+проверки', re.I), None),
    ('платные услуги', re.compile(r'платн\w*\s+(?:образовательн\w*\s+)?услуг', re.I), None),
    ('приказ', re.compile(r'\bприказ', re.I), re.compile(r'prikaz', re.I)),
    ('положение/правила', re.compile(r'\bположени|\bправила\b|\bпорядок\b|\bпорядке\b|регламент', re.I),
     re.compile(r'polozhen|pravila', re.I)),
    ('план работы', re.compile(r'\bплан\b', re.I), None),
]
# документ, который лишь упоминает учебный план или расписание: «Положение об индивидуальном учебном плане»,
# «Приказ об утверждении расписания ГИА» — тип по первому слову
LEADING_TYPES = [
    ('положение/правила', re.compile(r'^\W*(?:положени|порядок|правила\b|регламент)', re.I)),
    ('приказ', re.compile(r'^\W*(?:приказ|распоряжени|постановлени)', re.I)),
]
SHORT_YEAR = re.compile(r'(?<!\d)([12]\d)\s*[-_]\s*([12]\d)(?!\d)')
ACADEMIC_YEAR = re.compile(r'(?<!\d)(20[12]\d)\s*[-–—/_]\s*(?:20)?([12]\d)(?!\d)')
YEAR = re.compile(r'(?<!\d)(20[12]\d)(?!\d)')
DAY = re.compile(r'(?<!\d)(20[12]\d)-(\d\d)-(\d\d)(?!\d)')


def Classify(doc):
    """(тип, источник): itemprop, затем текст ссылки, затем заголовок раздела и текст перед ссылкой, затем адрес"""
    url_path = unquote(urlsplit(doc['url']).path)
    name = url_path.rsplit('/', 1)[-1]
    label = ' '.join(filter(None, [doc.get('text'), doc.get('title')]))
    context = ' '.join(filter(None, [doc.get('before', '')[-150:], doc.get('heading')]))
    # меню из папки /food/ — по имени файла, оно стандартное
    for doc_type, _, name_re in TYPE_RULES[:3]:
        if name_re.search(name):
            return doc_type, 'filename'
    for doc_type, text_re in LEADING_TYPES:
        if text_re.search(label):
            return doc_type, 'text'
    prop = doc.get('itemprop')
    if prop in ITEMPROP_TYPES:
        # в разделе «Образование» за itemprop учебного плана часто прячется вся строка таблицы;
        # если текст ссылки явно про другой документ — верим тексту
        by_text = next((t for t, text_re, _ in TYPE_RULES if text_re and text_re.search(label)), None)
        if by_text and by_text != ITEMPROP_TYPES[prop] and prop in ('opMain', 'methodology', 'eduPr', 'eduPrac'):
            return by_text, 'text'
        return ITEMPROP_TYPES[prop], 'itemprop'
    for doc_type, text_re, _ in TYPE_RULES:
        if text_re and text_re.search(label):
            return doc_type, 'text'
    # имя файла: транслитом (Uchebnyy_plan_OOO.pdf) или по-русски
    for doc_type, text_re, name_re in TYPE_RULES:
        if (name_re and name_re.search(name)) or (text_re and text_re.search(name.replace('_', ' ').replace('-', ' '))):
            return doc_type, 'filename'
    for doc_type, text_re, _ in TYPE_RULES:
        if text_re and text_re.search(context):
            return doc_type, 'context'
    for doc_type, _, name_re in TYPE_RULES:
        if name_re and name_re.search(url_path):
            return doc_type, 'url'
    page = ' '.join(filter(None, [doc.get('page_title'), unquote(doc.get('page', ''))]))
    for doc_type, text_re, url_re in TYPE_RULES[3:]:
        if (text_re and text_re.search(page)) or (url_re and url_re.search(page)):
            return doc_type, 'page'
    return 'другое', None


def SchoolYear(doc, doc_type):
    """Учебный год документа ('2024/2025'); для ежедневного меню — дата"""
    name = unquote(urlsplit(doc['url']).path).rsplit('/', 1)[-1]
    day = DAY.search(name)
    if day:
        y, m = int(day.group(1)), int(day.group(2))
        return f'{y}/{y + 1}' if m >= 8 else f'{y - 1}/{y}', f'{day.group(1)}-{day.group(2)}-{day.group(3)}'
    for text in (doc.get('text'), doc.get('title'), name, doc.get('before', '')[-100:], doc.get('heading')):
        if not text:
            continue
        match = ACADEMIC_YEAR.search(text)
        if match:
            y1, y2 = int(match.group(1)), 2000 + int(match.group(2))
            if y2 == y1 + 1:
                return f'{y1}/{y2}', None
        if text is name:
            match = SHORT_YEAR.search(text)
            if match and int(match.group(2)) == int(match.group(1)) + 1:
                return f'20{match.group(1)}/20{match.group(2)}', None
        if doc_type == 'меню (типовое)':
            match = re.search(r'tm(20\d\d)', name, re.I)
            if match:
                y = int(match.group(1))
                return f'{y - 1}/{y}', None
    for text in (doc.get('text'), name):
        match = YEAR.search(text or '')
        if match:
            return match.group(1), None
    return None, None


def Ext(url):
    path = unquote(urlsplit(url).path).lower()
    match = re.search(r'\.([a-z0-9]{2,5})$', path)
    if match:
        return match.group(1)
    if 'docs.google' in url or 'drive.google' in url:
        return 'google'
    if 'disk.yandex' in url or 'yadi.sk' in url:
        return 'yadisk'
    return None


def BestRecords():
    """Номера строк с лучшей записью каждого сайта в сыром файле (файл в несколько ГБ целиком в память не влезает).
    Повтор заменяет прошлую запись, только если он удачнее"""
    best = {}
    with OpenText(RAW_FILE) as file:
        for number, line in enumerate(file):
            try:
                site = json.loads(line)
            except json.JSONDecodeError:
                continue
            n_docs = len(site.get('docs', []))
            old = best.get(site['base'])
            if old is None or n_docs >= old[1]:
                best[site['base']] = (number, n_docs)
    return {number for number, _ in best.values()}


def Build():
    ref = Targets()
    publics = ref[['id', 'public_name', 'region', 'inn', 'base']].drop_duplicates()
    # один сайт — несколько пабликов: id через «;», чтобы документ не дублировался
    ids = publics.groupby('base').agg(ids=('id', lambda s: ';'.join(sorted(set(s)))),
                                      public_name=('public_name', 'first'), region=('region', 'first'),
                                      inn=('inn', lambda s: ';'.join(sorted(set(s.dropna()))))).to_dict('index')
    empty = {'ids': None, 'public_name': None, 'region': None, 'inn': None}
    columns = ['ids', 'public_name', 'region', 'inn', 'base', 'doc_type', 'type_source', 'school_year', 'date', 'ext',
               'link_text', 'itemprop', 'heading', 'url', 'page']
    best = BestRecords()
    site_rows, n_docs, doc_counts, doc_sites = [], 0, {}, {}
    # документы пишем построчно, по одному сайту за раз
    with OpenText(RAW_FILE) as raw, OpenText(DOCS_FILE, 'w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        for number, line in enumerate(raw):
            if number not in best:
                continue
            site = json.loads(line)
            base = site['base']
            info = ids.get(base, empty)
            types = {}
            for doc in site.get('docs', []):
                doc_type, source = Classify(doc)
                year, date = SchoolYear(doc, doc_type)
                types[doc_type] = types.get(doc_type, 0) + 1
                writer.writerow({**info, 'base': base, 'doc_type': doc_type, 'type_source': source, 'school_year': year,
                                 'date': date, 'ext': Ext(doc['url']), 'link_text': doc.get('text') or doc.get('title'),
                                 'itemprop': doc.get('itemprop'), 'heading': doc.get('heading'), 'url': doc['url'],
                                 'page': doc['page']})
            n_docs += sum(types.values())
            for doc_type, n in types.items():
                doc_counts[doc_type] = doc_counts.get(doc_type, 0) + n
                doc_sites[doc_type] = doc_sites.get(doc_type, 0) + 1
            site_rows.append({**info, 'base': base, 'status': site['status'], 'final': site.get('final'),
                              'n_pages': len(site.get('pages', [])), 'n_docs': len(site.get('docs', [])), **types})
    site_table = pd.DataFrame(site_rows)
    site_table.to_csv(SITES_FILE, index=False)
    with_docs = (site_table['n_docs'] > 0).sum()
    Log(f'{DOCS_FILE}: {n_docs} документов с {with_docs} сайтов')
    Log('Сайтов по статусу: ' + str(site_table['status'].value_counts().to_dict()))
    counts = pd.DataFrame({'size': doc_counts, 'nunique': doc_sites}).sort_values('size', ascending=False)
    Log('Типы (документов / сайтов):\n' + counts.to_string())

if __name__ == '__main__':
    if '--build' in sys.argv:
        Build()
    else:
        Scrape(limit=60 if '--test' in sys.argv else None, retry='--retry' in sys.argv, gosweb='--gosweb' in sys.argv)
