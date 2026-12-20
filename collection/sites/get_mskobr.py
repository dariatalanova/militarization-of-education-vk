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

# сайты московских школ (платформа mskobr.ru / school.mos.ru) — открываются только с российского IP
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
ORGS_FILE = os.path.join(DATA_DIR, 'orgs', 'orgs_sites.csv')
SITES_FILE = os.path.join(DATA_DIR, 'vk', 'groups_sites.csv')
RAW_FILE = os.path.join(DATA_DIR, 'sites', 'raw', 'mskobr_raw.jsonl')
PUBLICS_FILE = os.path.join(DATA_DIR, 'orgs', 'reference_publics.csv')
SCHOOLS_FILE = os.path.join(DATA_DIR, 'sites', 'info', 'mskobr_school_info.csv')
PEOPLE_FILE = os.path.join(DATA_DIR, 'sites', 'people', 'mskobr_people.csv')
COURSES_FILE = os.path.join(DATA_DIR, 'sites', 'people', 'mskobr_people_courses.csv')

API_APP = 'https://api-app.mskobr.ru/api/v3'
# страницы-редакторы: текст, который школа набирает сама
PAGES = {
    'equipment': '/info_edu/support_and_equipment',
    'results': '/o-nas/results',
    'achievements': '/o-nas/nashi-dostizheniya',
    'gia': '/uchashimsya/gia/eg',
}
DETAILS_LIMIT = None  # карточек сотрудников на школу (образование, стаж); None — все

WORKERS = 3  # школ параллельно
DELAY = (0.5, 1.0)
REQUEST_TIMEOUT = 30
RETRY_LIMIT = 3

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 '
                  '(KHTML, like Gecko) Chrome/129.0 Safari/537.36',
    'Accept-Language': 'ru',
}


def Request(session, url, method='get', **kwargs):
    """JSON ответа; None — страницы нет или ошибка"""
    for attempt in range(1, RETRY_LIMIT + 1):
        time.sleep(random.uniform(*DELAY))
        try:
            r = session.request(method, url, timeout=REQUEST_TIMEOUT, **kwargs)
        except requests.exceptions.RequestException as e:
            print(f'    ошибка {url}: {type(e).__name__}, повтор {attempt}/{RETRY_LIMIT}', flush=True)
            time.sleep(5 * attempt)
            continue
        if r.status_code == 404:
            return None
        if r.status_code != 200:
            print(f'    {r.status_code} {url}, повтор {attempt}/{RETRY_LIMIT}', flush=True)
            time.sleep(5 * attempt)
            continue
        try:
            return r.json()
        except ValueError:
            return r.text
    return None


def ScrapeHost(host):
    session = requests.Session()
    session.headers.update(HEADERS)
    site = f'https://{host}'
    print(f'  {host}: начинаю', flush=True)
    main = Request(session, site)
    if not isinstance(main, str):
        print(f'  {host}: сайт не открывается', flush=True)
        return {'status': 'unreachable'}
    eo = re.search(r'data-eo-id="(\d+)"', main)
    if not eo:
        return {'status': 'no_eo_id'}
    eo = eo.group(1)

    res = {'status': 'ok', 'eo_id': eo,
           'organization': Request(session, f'{API_APP}/organization/{eo}'),
           'classes': Request(session, f'{API_APP}/classes/{eo}'),
           'managers': Request(session, f'{site}/v1/api/staff/items?code_role=director,zamdir'),
           'staff': Request(session, f'{site}/v1/api/staff/items?code_role=teacher,employee'),
           'pages': {}, 'details': {}}
    for name, path in PAGES.items():
        page = Request(session, f'{site}/v1/api/page/id', method='post', json={'path': path})
        page_id = ((page or {}).get('data') or {}).get('id') if isinstance(page, dict) else None
        if page_id:
            res['pages'][name] = Request(session, f'{site}/v1/api/page/content/{page_id}')

    # карточка сотрудника: образование, квалификация, стаж
    people = [*((res['managers'] or {}).get('items') or {}), *((res['staff'] or {}).get('items') or {})]
    people = people[:DETAILS_LIMIT]
    print(f'  {host}: школа скачана, карточек сотрудников: {len(people)}', flush=True)
    for i, hash_id in enumerate(people, 1):
        res['details'][hash_id] = Request(session, f'{site}/v1/api/staff/{hash_id}')
        if i % 50 == 0:
            print(f'  {host}: карточек {i}/{len(people)}', flush=True)
    return res


def GetHosts():
    """Хост сайта -> id пабликов, которые на него ссылаются"""
    orgs = pd.read_csv(ORGS_FILE, low_memory=False, usecols=['id', 'site_host'])
    sites = pd.read_csv(SITES_FILE, low_memory=False, usecols=['owner_id', 'site_host'])
    sites['id'] = sites['owner_id'].abs()
    hosts = pd.concat([orgs, sites[['id', 'site_host']]]).dropna().drop_duplicates()
    hosts = hosts[hosts['site_host'].str.endswith('.mskobr.ru')]
    return hosts.groupby('site_host')['id'].agg(lambda x: sorted(set(x))).to_dict()


def DoneHosts():
    if not os.path.exists(RAW_FILE):
        return set()
    with open(RAW_FILE, encoding='utf-8') as file:
        return {json.loads(line)['host'] for line in file if line.strip()}


def Scrape(limit=None):
    hosts = GetHosts()
    done = DoneHosts()
    todo = [h for h in sorted(hosts) if h not in done][:limit]
    print(f'Сайтов: {len(hosts)}, уже собрано: {len(done)}, сейчас: {len(todo)}', flush=True)
    write_lock = threading.Lock()
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(ScrapeHost, h): h for h in todo}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            host = futures[future]
            try:
                res = future.result()
            except Exception as e:
                print(f'[{i}/{len(todo)}] {host}: ошибка {type(e).__name__}: {e}', flush=True)
                continue
            with write_lock, open(RAW_FILE, 'a', encoding='utf-8') as file:
                file.write(json.dumps({'host': host, 'ids': [int(x) for x in hosts[host]], **res},
                                      ensure_ascii=False) + '\n')
            left = (time.time() - started) / i * (len(todo) - i) / 3600
            print(f'[{i}/{len(todo)}] {host}: {res["status"]}, сотрудников {len(res.get("details") or {})}, '
                  f'осталось ~{left:.1f} ч', flush=True)
    print('Готово', flush=True)


# ---------- сборка таблиц ----------

# материальная база и ЕГЭ — свободный текст школы, вытаскиваем, что получается
CABINETS = re.compile(r'(?:количеств\w*|всего)\s+(?:учебных\s+|оборудованных\s+)*кабинет\w*\s*(?:[–—:-]|составляет)?\s*(\d{1,3})\b'
                      r'|учебн\w*\s+кабинет\w*\s*[–—:-]\s*(\d{1,3})\b', re.I)
BOOKS = re.compile(r'(\d[\d\s]{0,8}\d)\s*экз', re.I)
COMPUTERS = re.compile(r'(?:компьютер\w*|ноутбук\w*|моноблок\w*|ПК)\s*(?:шт\.?)?\s*[–—:-]?\s*(\d{1,4})\b(?!\s*(?:г\.|год|м2|м\b|%))', re.I)
# «7 стобалльников», «стобалльников – 3», «100 баллов – 3 выпускника», «Набрали 100 баллов по предмету - 14 чел.»
EGE_100 = re.compile(r'(\d{1,3})\s+стобалльник\w*|стобалльник\w*\s*[–—:-]\s*(\d{1,3})\b'
                     r'|100\s+балл\w*(?:\s+по\s+(?:\w+\s+){0,2}?\w+)?\s*[–—:-]\s*(\d{1,3})\s*(?:выпускник|чел|ученик|обучающ)', re.I)
EGE_100_MENTION = re.compile(r'стобалльник|100\s+балл\w*\s+(?:на|по)\s+(?:ЕГЭ|\w+\s+(?:язык|математик))|ЕГЭ[^.]{0,60}100\s+балл', re.I)


def ReadRaw():
    rows = []
    with open(RAW_FILE, encoding='utf-8') as file:
        for line in file:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def Clean(fragment):
    text = str(fragment or '').replace('\\r', ' ').replace('\\n', ' ').replace('\\t', ' ')
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', text))).strip()


def PageBlocks(page):
    """Блоки страницы-редактора: alias -> текст"""
    if not isinstance(page, dict):
        return {}
    blocks = {}
    for i, block in enumerate(page.get('blocks') or []):
        data = json.dumps(block['data'], ensure_ascii=False) if block.get('data') else ''
        blocks[block.get('alias_block') or f'block_{i}'] = Clean(f"{block.get('old_data') or ''} {data}")
    return blocks


def Numbers(pattern, text, low, high):
    found = []
    for match in pattern.finditer(text or ''):
        value = next(g for g in match.groups() if g)
        value = float(re.sub(r'\s', '', value).replace(',', '.'))
        if low <= value <= high:
            found.append(value)
    return found


def ParseEquipment(page):
    blocks = PageBlocks(page)
    cabinets = Numbers(CABINETS, blocks.get('info_cabinet'), 5, 500)
    books = Numbers(BOOKS, blocks.get('info_library'), 100, 1_000_000)
    computers = Numbers(COMPUTERS, ' '.join(blocks.values()), 1, 5000)
    return {
        'mto_cabinets': max(cabinets) if cabinets else None,
        'mto_library_books': max(books) if books else None,  # обычно самый большой — общий фонд
        'mto_computers': max(computers) if computers else None,
    }


def ParseEge(pages):
    text = ' '.join(Clean(' '.join(PageBlocks(pages.get(k)).values())) for k in ('results', 'achievements', 'gia'))
    n100 = Numbers(EGE_100, text, 1, 300)
    return {
        'ege_100_points': max(n100) if n100 else None,  # число стобалльников, если школа его называет
        'ege_100_mentioned': bool(EGE_100_MENTION.search(text)),
    }


def SchoolRow(r):
    org = ((r.get('organization') or {}).get('data')) or {}
    director = org.get('Director') or {}
    classes = [c for g in (((r.get('classes') or {}).get('data') or {}).get('items') or [])
               for c in (g.get('group') or {}).get('items') or []]
    pupils = [int(c['PUPILS_QUANTITY']) for c in classes if str(c.get('PUPILS_QUANTITY') or '').isdigit()]
    return {
        'site_host': r['host'],
        'scrape_status': r['status'],
        'eo_id': r.get('eo_id'),
        'inn': org.get('inn'),
        'ogrn': org.get('ogrn'),
        'short_name': org.get('short_name'),
        'full_name': org.get('full_name'),
        'type_org': org.get('type_org'),
        'district': org.get('district_name'),
        'rating': (org.get('Rating') or {}).get('rating'),
        'director': director.get('full_name'),
        'director_attestation_until': (((director.get('Attestation') or {}).get('finish')) or '')[:10] or None,
        'n_classes': len(classes) or None,
        'n_pupils': sum(pupils) or None,
        'education_programs': '; '.join(p['clean_title'] for p in org.get('educational_programs') or []
                                        if p.get('status') == 'Да') or None,
        'city_projects': '; '.join(p['name_project'] for p in org.get('CityProject') or []) or None,
        'n_leadership': len(((r.get('managers') or {}).get('items')) or {}),
        'n_staff': len(((r.get('staff') or {}).get('items')) or {}),
        **ParseEquipment((r.get('pages') or {}).get('equipment')),
        **ParseEge(r.get('pages') or {}),
    }


def Positions(person):
    return '; '.join(dict.fromkeys(p['position_name'] for names in (person.get('position_names') or {}).values()
                                   for p in names if p.get('position_name')))


def PeopleRows(r):
    """Сотрудники школы: руководство и педсостав, с данными из карточки"""
    groups = {g['id']: g.get('title') for g in ((r.get('staff') or {}).get('groups') or [])}
    people = {}
    for role_group, key in (('leadership', 'managers'), ('teacher', 'staff')):
        for hash_id, person in (((r.get(key) or {}).get('items')) or {}).items():
            if hash_id in people:
                continue  # руководитель есть и в списке педсостава — оставляем одну строку
            roles = [c['code_role'] for c in person.get('position_code_roles') or []]
            card = (r.get('details') or {}).get(hash_id) or {}
            card = card if isinstance(card, dict) else {}
            courses = card.get('staff_qualifications') or []
            people[hash_id] = {
                'site_host': r['host'],
                'hash_id': hash_id,
                'role_group': role_group if role_group == 'leadership' or 'teacher' in roles else 'employee',
                'is_director': 'director' in roles,
                'section': '; '.join(filter(None, (groups.get(g) for g in person.get('groups') or []))) or None,
                'full_name': (person.get('fio') or '').strip() or None,
                'position': Positions(person) or None,
                'education_level': card.get('education_level') or None,
                'education': '; '.join(', '.join(str(e[k]) for k in ('education_name', 'specialty', 'qualification', 'education_year') if e.get(k))
                                       for e in card.get('staff_educations') or []) or None,
                'academic_degree': card.get('academic_degree') or None,
                'academic_title': card.get('academic_title') or None,
                'attestation': card.get('attestation_rezult') or None,
                'ped_experience_years': round(card['ped_stag'] / 12, 1) if card.get('ped_stag') else None,
                'disciplines': '; '.join(dict.fromkeys(d['sub_name'] for d in card.get('staff_disciplines') or [] if d.get('sub_name'))) or None,
                'n_courses': len(courses) if card else None,
                'last_course_year': max((c['qualification_year'] for c in courses if c.get('qualification_year')), default=None),
                'awards': '; '.join(a['reward_detail'] for a in card.get('reward_detail') or [] if a.get('reward_detail')) or None,
                'courses': courses,
            }
    return list(people.values())


def BuildTables():
    raw = ReadRaw()
    # из опорного файла берём только id и название; сайт нужен лишь для связки
    publics = pd.read_csv(PUBLICS_FILE, low_memory=False, usecols=['id', 'public_name', 'site_host'])
    publics = publics[publics['site_host'].isin({r['host'] for r in raw})]

    schools = pd.DataFrame([SchoolRow(r) for r in raw])
    info = publics.merge(schools, on='site_host', how='left').drop(columns='site_host')
    info.to_csv(SCHOOLS_FILE, index=False)

    people = pd.DataFrame([p for r in raw if r['status'] == 'ok' for p in PeopleRows(r)])
    people = publics.merge(people, on='site_host', how='inner').drop(columns='site_host')
    people.insert(0, 'person_id', range(1, len(people) + 1))
    # курсы повышения квалификации — отдельной таблицей, связь по person_id
    courses = pd.DataFrame([{'person_id': pid, 'year': c.get('qualification_year'), 'hours': c.get('number_hours'),
                             'course_name': c.get('course_name'), 'organization': c.get('qualification_name')}
                            for pid, cs in zip(people['person_id'], people['courses']) for c in cs])
    courses.to_csv(COURSES_FILE, index=False)
    people.drop(columns=['courses', 'hash_id']).to_csv(PEOPLE_FILE, index=False)

    print(f"Школ: {len(info)} ({info['scrape_status'].value_counts().to_dict()}) -> {SCHOOLS_FILE}")
    print(f"Людей: {len(people)} ({people['role_group'].value_counts().to_dict()}), директоров: {people['is_director'].sum()} -> {PEOPLE_FILE}")
    print(f"Курсов: {len(courses)} -> {COURSES_FILE}")


if __name__ == '__main__':
    if '--build' not in sys.argv:
        args = [int(a) for a in sys.argv[1:] if a.isdigit()]
        Scrape(*args)
    BuildTables()
