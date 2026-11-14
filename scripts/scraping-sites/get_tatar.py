import os
import re
import sys
import json
import time
import html
import random
import threading
import concurrent.futures
import requests
import pandas as pd

# сайты школ и детсадов Татарстана на платформе «Электронное образование РТ» (edu.tatar.ru)
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
PUBLICS_FILE = os.path.join(DATA_DIR, 'orgs', 'reference_publics.csv')
RAW_FILE = os.path.join(DATA_DIR, 'sites', 'raw', 'tatar_raw.jsonl')
# второй проход: подстраницы материальной базы и сайты, где раздел «Сведения» называется иначе
PASS2_FILE = os.path.join(DATA_DIR, 'sites', 'raw', 'tatar_pass2_raw.jsonl')
SCHOOLS_FILE = os.path.join(DATA_DIR, 'sites', 'info', 'tatar_school_info.csv')
PEOPLE_FILE = os.path.join(DATA_DIR, 'sites', 'people', 'tatar_people.csv')
COURSES_FILE = os.path.join(DATA_DIR, 'sites', 'people', 'tatar_people_courses.csv')
LOG_FILE = os.path.join(DATA_DIR, 'logs', 'tatar_errors.log')

BASE = 'https://edu.tatar.ru'
HOSTS = ['edu.tatar.ru', 'edu-2.tatar.ru']

WORKERS = 3
DELAY = (1.0, 2.0)
REQUEST_TIMEOUT = 30
RETRY_LIMIT = 3
PAUSE_ON_BLOCK = 600
# раздел «Руководство. Педсостав» школа строит сама деревом страниц — обходим вглубь с ограничениями
MAX_DEPTH = 3
MAX_STAFF_PAGES = 150

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 '
                  '(KHTML, like Gecko) Chrome/129.0 Safari/537.36',
    'Accept-Language': 'ru',
}

SCHOOL_ROOT = re.compile(r'<a href="(/[^"]+)">\s*<img[^>]+class="school_photo"')
MENU_LINK = re.compile(r'<a[^>]+href="([^"#]+)"[^>]*title="([^"]+)"')
BODY_LINK = re.compile(r'<a[^>]+href="(/[^"#?]+?\.htm)"[^>]*>(.*?)</a>', re.S)
CARD_ROW = re.compile(r'<strong>([^<]+:)</strong></td>\s*<td[^>]*>(.*?)</td>', re.S)
STAFF_SECTION = re.compile(r'^\s*(?:Руководство|Педагогическ|Педсостав|Кадров|Наш\w*\s+коллектив)', re.I)
# «Сведения об образовательной организации», «Сведения об учреждении», «Основные сведения…», «Cведения» с латинской C
SVED_SECTION = re.compile(r'^\s*(?:Основные\s+)?[СC]ведения\s+об?\s+(?:образовательн|учрежд|организац|ОО\b)', re.I)
MTO_MAX_PAGES = 25
MTO_SECTION = re.compile(r'^\s*Материально', re.I)
GIA_SECTION = re.compile(r'итогов\w* аттестац|ЕГЭ|ГИА', re.I)

pause_until = [0.0]
pause_lock = threading.Lock()
write_lock = threading.Lock()


def Log(message):
    line = f'[{time.strftime("%H:%M:%S")}] {message}'
    print(line, flush=True)
    with open(LOG_FILE, 'a', encoding='utf-8') as file:
        file.write(line + '\n')


def Get(session, url):
    for attempt in range(1, RETRY_LIMIT + 1):
        while time.time() < pause_until[0]:
            time.sleep(5)
        time.sleep(random.uniform(*DELAY))
        try:
            r = session.get(url if url.startswith('http') else BASE + url, timeout=REQUEST_TIMEOUT)
        except requests.exceptions.RequestException as e:
            Log(f'Ошибка {url}: {type(e).__name__}, повтор {attempt}/{RETRY_LIMIT}')
            time.sleep(5 * attempt)
            continue
        if r.status_code in (403, 429):
            with pause_lock:
                if time.time() >= pause_until[0]:
                    Log(f'HTTP {r.status_code} на {url} — похоже на блокировку, пауза {PAUSE_ON_BLOCK // 60} мин')
                    pause_until[0] = time.time() + PAUSE_ON_BLOCK
            continue
        if r.status_code == 404:
            return None
        if r.status_code >= 500:
            time.sleep(5 * attempt)
            continue
        return r.text
    return None


def Text(fragment):
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', fragment or ''))).strip()


def Body(page):
    """Содержимое страницы без меню и шапки"""
    i = (page or '').find('<div id="school_data">')
    if i == -1:
        return ''
    j = page.find('<div id="school_bottom">', i)
    return page[i:j if j != -1 else None]


def Card(page):
    """Визитная карточка школы (есть на каждой странице): адрес, руководитель, сколько учеников и учителей"""
    return {Text(k).rstrip(':'): Text(v) for k, v in CARD_ROW.findall(page or '')}


def StaffCard(body):
    """Карточка сотрудника платформы: ФИО в h1, поля «Должность», стаж, образование; курсы — повторяющимися блоками"""
    if '<strong>Должность</strong>' not in body:
        return None
    name = re.search(r'<h1>(.*?)</h1>', body, re.S)
    card = {'full_name': Text(name.group(1)) if name else None, 'courses': [], 'retraining': []}
    section = None
    for m in re.finditer(r'<h3>(.*?)</h3>|<strong>(.*?)</strong>\s*<p>(.*?)</p>', body, re.S):
        if m.group(1) is not None:
            section = Text(m.group(1))
            continue
        key, value = Text(m.group(2)).rstrip(':'), Text(m.group(3))
        if section == 'Повышение квалификации':
            if key == 'Год' or not card['courses']:
                card['courses'].append({})
            card['courses'][-1][key] = value
        elif section == 'Профессиональная переподготовка':
            if key.startswith('Направление') or not card['retraining']:
                card['retraining'].append({})
            card['retraining'][-1][key] = value
        else:
            card[key] = value
    return card


def CrawlStaff(session, start):
    """Обход дерева раздела: карточки сотрудников и текст страниц без карточек (там ФИО бывают списком)"""
    seen, cards, texts = set(), [], []
    queue = [(start, 0)]
    while queue and len(seen) < MAX_STAFF_PAGES:
        url, depth = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)
        body = Body(Get(session, url))
        card = StaffCard(body)
        if card:
            card['url'] = url
            cards.append(card)
            continue
        texts.append(Text(body)[:5000])
        if depth < MAX_DEPTH:
            queue += [(u, depth + 1) for u, _ in BODY_LINK.findall(body) if u not in seen]
    return {'cards': cards, 'texts': texts, 'pages': len(seen)}


def ScrapeSchool(path):
    session = requests.Session()
    session.headers.update(HEADERS)
    page = Get(session, path)
    if not page:
        return {'status': 'unreachable'}
    # ссылка из паблика может вести на внутреннюю страницу — корень школы берём из левого меню
    root = SCHOOL_ROOT.search(page)
    root = root.group(1) if root else path
    if root != path:
        page = Get(session, root) or page
    res = {'status': 'ok', 'root': root, 'card': Card(page), 'staff': [], 'mto': None, 'gia': None}

    menu = {Text(t): u for u, t in MENU_LINK.findall(page)}
    sved = next((u for t, u in menu.items() if SVED_SECTION.search(t)), None)
    gia = next((u for t, u in menu.items() if GIA_SECTION.search(t)), None)
    if gia:
        res['gia'] = Text(Body(Get(session, gia)))[:20000]
    # разделы ищем на странице «Сведения», а если её нет — прямо в главном меню
    sections = [(u, Text(t)) for u, t in BODY_LINK.findall(Body(Get(session, sved)))] if sved else []
    sections += [(u, t) for t, u in menu.items() if STAFF_SECTION.search(t) or MTO_SECTION.search(t)]
    if not sections:
        res['status'] = 'no_svedeniya'
        return res
    staff_urls = set()
    for url, title in sections:
        if STAFF_SECTION.search(title) and url not in staff_urls:
            staff_urls.add(url)
            res['staff'].append({'title': title, **CrawlStaff(session, url)})
        elif MTO_SECTION.search(title) and res['mto'] is None:
            res['mto'] = CrawlText(session, url)
    return res


def CrawlText(session, start):
    """Текст раздела вместе с подстраницами (материальную базу школы раскладывают по подразделам)"""
    seen, texts = set(), []
    queue = [(start, 0)]
    while queue and len(seen) < MTO_MAX_PAGES:
        url, depth = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)
        body = Body(Get(session, url))
        texts.append(Text(body))
        if depth < 2:
            queue += [(u, depth + 1) for u, _ in BODY_LINK.findall(body) if u not in seen]
    return ' '.join(texts)[:60000]


def ScrapeMto(path, root):
    """Второй проход для уже собранной школы: только материальная база с подстраницами"""
    session = requests.Session()
    session.headers.update(HEADERS)
    page = Get(session, root)
    if not page:
        return {'status': 'unreachable'}
    menu = {Text(t): u for u, t in MENU_LINK.findall(page)}
    sved = next((u for t, u in menu.items() if SVED_SECTION.search(t)), None)
    sections = [(u, Text(t)) for u, t in BODY_LINK.findall(Body(Get(session, sved)))] if sved else []
    sections += [(u, t) for t, u in menu.items() if MTO_SECTION.search(t)]
    mto = next((u for u, t in sections if MTO_SECTION.search(t)), None)
    return {'status': 'ok', 'mto': CrawlText(session, mto) if mto else None}


def Pass2(limit=None):
    """Сайты без найденного раздела «Сведения» — заново целиком; остальные — материальная база с подстраницами"""
    raw = {r['path']: r for r in ReadRaw()}
    done = set()
    if os.path.exists(PASS2_FILE):
        with open(PASS2_FILE, encoding='utf-8') as file:
            done = {json.loads(line)['path'] for line in file if line.strip()}
    todo = [p for p, r in sorted(raw.items()) if r['status'] != 'unreachable' and p not in done][:limit]
    Log(f'Второй проход: {len(todo)} сайтов')
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(ScrapeSchool if raw[p]['status'] == 'no_svedeniya' else ScrapeMto,
                               *((p,) if raw[p]['status'] == 'no_svedeniya' else (p, raw[p].get('root') or p))): p for p in todo}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            path = futures[future]
            try:
                res = future.result()
            except Exception as e:
                Log(f'{path}: ошибка {type(e).__name__}: {e}')
                continue
            with write_lock, open(PASS2_FILE, 'a', encoding='utf-8') as file:
                file.write(json.dumps({'path': path, 'full': raw[path]['status'] == 'no_svedeniya', **res}, ensure_ascii=False) + '\n')
            left = (time.time() - started) / i * (len(todo) - i) / 3600
            print(f'[{i}/{len(todo)}] {path}: {res["status"]}, МТО {len(res.get("mto") or "")} симв., осталось ~{left:.1f} ч', flush=True)
    Log('Второй проход готов')


def SchoolPaths():
    """Путь сайта школы на edu.tatar.ru -> id пабликов"""
    ref = pd.read_csv(PUBLICS_FILE, dtype=str, low_memory=False)
    ref = ref[ref['site_host'].isin(HOSTS)]
    path = ref['site'].str.extract(r'tatar\.ru(/[^?#\s]*)')[0].str.rstrip('/')
    ref = ref.assign(path=path)[(path.fillna('').str.count('/') >= 1) & ~path.fillna('').isin(['', '/logon'])]
    return ref.groupby('path')['id'].agg(lambda x: sorted(set(map(int, x)))).to_dict()


def DonePaths():
    if not os.path.exists(RAW_FILE):
        return set()
    with open(RAW_FILE, encoding='utf-8') as file:
        return {json.loads(line)['path'] for line in file if line.strip()}


def Scrape(limit=None):
    paths = SchoolPaths()
    done = DonePaths()
    todo = [p for p in sorted(paths) if p not in done][:limit]
    Log(f'Сайтов: {len(paths)}, уже собрано: {len(done)}, сейчас: {len(todo)}')
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(ScrapeSchool, p): p for p in todo}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            path = futures[future]
            try:
                res = future.result()
            except Exception as e:
                Log(f'{path}: ошибка {type(e).__name__}: {e}')
                continue
            with write_lock, open(RAW_FILE, 'a', encoding='utf-8') as file:
                file.write(json.dumps({'path': path, 'ids': paths[path], **res}, ensure_ascii=False) + '\n')
            n_cards = sum(len(s['cards']) for s in res.get('staff', []))
            left = (time.time() - started) / i * (len(todo) - i) / 3600
            print(f'[{i}/{len(todo)}] {path}: {res["status"]}, карточек {n_cards}, осталось ~{left:.1f} ч', flush=True)
    Log('Готово')


# ---------- сборка таблиц ----------

NUMBER = re.compile(r'\d[\d\s]*')
# материальная база — свободный текст школы: признаки наличия и пара чисел
FEATURES = {
    'has_sport_hall': r'спортивн\w*\s+зал|физкультурн\w*\s+зал',
    'has_library': r'библиотек',
    'has_canteen': r'столов|пищеблок',
    'has_medical_room': r'медицинск\w*\s+(?:кабинет|блок|пункт)|медкабинет',
    'has_computer_class': r'кабинет\w*\s+информатик|компьютерн\w*\s+класс',
    'has_pool': r'(?<!мини-)(?<!сухой )(?<!сухого )бассейн',
    'has_tochka_rosta': r'точк\w*\s+роста',
}
CLASSROOMS = re.compile(r'(?:учебн\w*|оборудованн\w*)\s+(?:класс\w*|кабинет\w*)\s*(?:[–—:-]|составляет|всего)?\s*(\d{1,3})\b'
                        r'|(\d{1,3})\s+(?:учебн\w*|оборудованн\w*)\s+(?:класс|кабинет)', re.I)
BOOKS = re.compile(r'(\d[\d\s]{1,8}\d)\s*(?:экз|книг)', re.I)
COMPUTERS = re.compile(r'(?:компьютер\w*|ноутбук\w*|ПК)\s*(?:шт\.?)?\s*[–—:-]?\s*(\d{1,4})\b(?!\s*(?:г\.|год|м2|%))'
                       r'|(\d{1,4})\s+(?:персональн\w+\s+)?(?:компьютер|ноутбук)', re.I)
EGE_100 = re.compile(r'(\d{1,3})\s+стобалльник\w*|стобалльник\w*\s*[–—:-]\s*(\d{1,3})\b'
                     r'|100\s+балл\w*(?:\s+по\s+(?:\w+\s+){0,2}?\w+)?\s*[–—:-]\s*(\d{1,3})\s*(?:выпускник|чел|ученик|обучающ)', re.I)
EGE_100_MENTION = re.compile(r'стобалльник|100\s+балл\w*\s+(?:на|по)\s+(?:ЕГЭ|\w+\s+(?:язык|математик))|ЕГЭ[^.]{0,60}100\s+балл', re.I)
DIRECTOR = re.compile(r'^(?:и\.?\s?о\.?|врио)?\s*(?:директор|заведующ\w*|начальник)\b(?!\s+(?:по|хоз|библ|филиал|структурн))', re.I)
LEADERSHIP = re.compile(r'директор|заведующ|завуч|руководител|начальник', re.I)


def ReadRaw():
    rows = []
    with open(RAW_FILE, encoding='utf-8') as file:
        for line in file:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def FirstNumber(text):
    match = NUMBER.search(text or '')
    return int(re.sub(r'\s', '', match.group())) if match else None


def Numbers(pattern, text, low, high):
    found = []
    for match in pattern.finditer(text or ''):
        value = float(re.sub(r'\s', '', next(g for g in match.groups() if g)))
        if low <= value <= high:
            found.append(value)
    return found


def Years(text):
    """«20 лет», «2 года 3 месяца» -> 20.0 / 2.2"""
    years = re.search(r'(\d+)\s*(?:год|лет)', text or '')
    months = re.search(r'(\d+)\s*мес', text or '')
    if not years and not months:
        return FirstNumber(text)
    return round((int(years.group(1)) if years else 0) + (int(months.group(1)) / 12 if months else 0), 1)


def Normalize(name):
    return re.sub(r'\s+', ' ', (name or '').lower().replace('ё', 'е')).strip()


def SchoolRow(r):
    card = r.get('card') or {}
    mto = r.get('mto') or ''
    classrooms = Numbers(CLASSROOMS, mto, 1, 300)
    books = Numbers(BOOKS, mto, 100, 1_000_000)
    computers = [c for c in Numbers(COMPUTERS, mto, 1, 1500) if not 1990 <= c <= 2030]  # годы не считаем
    n100 = Numbers(EGE_100, r.get('gia') or '', 1, 300)
    return {
        'root': r.get('root'),
        'scrape_status': r['status'],
        'short_name': card.get('Короткое название'),
        'address': card.get('Адрес'),
        'director': card.get('Руководитель'),
        'founded': FirstNumber(card.get('Год основания учреждения')),
        'pupils_raw': card.get('У нас учатся'),
        'n_pupils': FirstNumber(card.get('У нас учатся')),
        'n_teachers': FirstNumber(card.get('У нас учат')),
        'n_staff_cards': sum(len(s['cards']) for s in r.get('staff') or []),
        'has_mto_page': bool(mto),
        **{k: (bool(re.search(v, mto, re.I)) if mto else None) for k, v in FEATURES.items()},
        'mto_classrooms': max(classrooms) if classrooms else None,
        'mto_library_books': max(books) if books else None,
        'mto_computers': max(computers) if computers else None,
        'ege_100_points': max(n100) if n100 else None,
        'ege_100_mentioned': bool(EGE_100_MENTION.search(r.get('gia') or '')) if r.get('gia') else None,
    }


def PeopleRows(r):
    """Сотрудники по карточкам; если директора среди карточек нет — строка из визитной карточки школы"""
    director = Normalize((r.get('card') or {}).get('Руководитель'))
    people = {}
    for section in r.get('staff') or []:
        for c in section['cards']:
            # один человек бывает заведён несколькими карточками (директор и учитель) — объединяем по ФИО
            key = Normalize(c.get('full_name')) or c.get('url')
            position = c.get('Должность') or None
            if key in people:
                known = people[key]
                if position and position not in (known['position'] or ''):
                    known['position'] = '; '.join(filter(None, [known['position'], position]))
                    if LEADERSHIP.search(position):
                        known['role_group'] = 'leadership'
                if len(c.get('courses') or []) > len(known['courses']):
                    known['courses'] = c['courses']
                    known['n_courses'] = len(c['courses'])
                continue
            is_director = bool(director) and Normalize(c.get('full_name')) == director or bool(DIRECTOR.search(position or ''))
            courses = c.get('courses') or []
            years = [FirstNumber(x.get('Год')) for x in courses]  # noqa: F841
            people[key] = {
                'root': r['root'],
                'role_group': 'leadership' if is_director or LEADERSHIP.search(position or '') else 'teacher',
                'is_director': is_director,
                'section': section['title'],
                'full_name': c.get('full_name'),
                'position': position,
                # предмет указан в блоках курсов повышения квалификации
                'subject': '; '.join(dict.fromkeys(x['Предмет'] for x in courses if x.get('Предмет'))) or c.get('Предмет') or None,
                'ped_experience_years': Years(c.get('Педагогический стаж')),
                'total_experience_years': Years(c.get('Общий стаж')),
                'position_experience_years': Years(c.get('Стаж в данной должности')),
                'education_level': c.get('Уровень профессионального образования') or None,
                'specialization': c.get('Специализация (по диплому)') or None,
                'qualification_category': c.get('Квалификация') or None,
                'academic_degree': c.get('Ученая степень') or None,
                'academic_title': c.get('Ученое звание') or None,
                'awards': c.get('Награды, звания') or None,
                'retraining': '; '.join(x.get('Направление переподготовки', '') for x in c.get('retraining') or []) or None,
                'n_courses': len(courses),
                'last_course_year': max([y for y in years if y and 1990 <= y <= 2100], default=None),
                'courses': courses,
            }
    # директор из визитной карточки — чтобы он был у каждой школы
    if director and not any(Normalize(p['full_name']) == director for p in people.values()):
        people['card'] = {'root': r['root'], 'role_group': 'leadership', 'is_director': True, 'section': 'Визитная карточка',
                          'full_name': (r.get('card') or {}).get('Руководитель'), 'position': 'Руководитель', 'courses': []}
    # директор по должности, а по визитной карточке другой человек — главным считаем визитную карточку
    if director:
        for p in people.values():
            p['is_director'] = Normalize(p['full_name']) == director
    return list(people.values())


def MergePass2(raw):
    """Второй проход поверх первого: сайт целиком — заменяем, материальную базу — берём более полную"""
    if not os.path.exists(PASS2_FILE):
        return raw
    with open(PASS2_FILE, encoding='utf-8') as file:
        second = {}
        for line in file:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            second[row['path']] = row
    merged = []
    for r in raw:
        p2 = second.get(r['path'])
        if p2 and p2['full'] and p2['status'] != 'unreachable':
            r = {**r, **{k: v for k, v in p2.items() if k not in ('path', 'full')}}
        elif p2 and len(p2.get('mto') or '') > len(r.get('mto') or ''):
            r = {**r, 'mto': p2['mto']}
        merged.append(r)
    return merged


def BuildTables():
    raw = MergePass2(ReadRaw())
    publics = pd.read_csv(PUBLICS_FILE, low_memory=False, usecols=['id', 'public_name'])
    # несколько ссылок из пабликов ведут в одну школу — данные берём по корню сайта
    links = pd.DataFrame([{'id': i, 'root': r.get('root') or r['path']} for r in raw for i in r['ids']]).drop_duplicates('id')
    links = links.merge(publics, on='id', how='left')[['id', 'public_name', 'root']]
    by_root = {}
    for r in raw:
        by_root.setdefault(r.get('root') or r['path'], r)

    schools = pd.DataFrame([SchoolRow({**r, 'root': root}) for root, r in by_root.items()])
    info = links.merge(schools, on='root', how='left')
    info['scrape_status'] = info['scrape_status'].fillna('not_scraped')
    info.drop(columns='root').to_csv(SCHOOLS_FILE, index=False)

    people = pd.DataFrame([p for root, r in by_root.items() if r['status'] != 'unreachable' for p in PeopleRows({**r, 'root': root})])
    people = links.merge(people, on='root', how='inner').drop(columns='root')
    people.insert(0, 'person_id', range(1, len(people) + 1))
    courses = pd.DataFrame([{'person_id': pid, 'year': FirstNumber(c.get('Год')), 'subject': c.get('Предмет'),
                             'course_name': c.get('Тема/проблема повышения квалификации'),
                             'organization': c.get('Обучающая организация')}
                            for pid, cs in zip(people['person_id'], people['courses']) for c in cs])
    courses.to_csv(COURSES_FILE, index=False)
    people.drop(columns='courses').to_csv(PEOPLE_FILE, index=False)

    print(f"Пабликов: {len(info)} ({info['scrape_status'].value_counts().to_dict()}) -> {SCHOOLS_FILE}")
    print(f"Людей: {len(people)} ({people['role_group'].value_counts().to_dict()}), директоров: {people['is_director'].sum()} -> {PEOPLE_FILE}")
    print(f"Курсов: {len(courses)} -> {COURSES_FILE}")


if __name__ == '__main__':
    args = [int(a) for a in sys.argv[1:] if a.isdigit()]
    if '--pass2' in sys.argv:
        Pass2(*args)
    elif '--build' not in sys.argv:
        Scrape(*args)
    BuildTables()
