"""Эксперимент 1, подход 2: шаблоны SQL-запросов с запасным вариантом.

Языковая модель не пишет SQL: она выбирает один шаблон из пула (TEMPLATES) и заполняет его параметры (Pick):
единицу времени, меру для рейтинга, число строк, названия и темы, которые надо искать в текстах постов
(«Движение первых», «Парта героя»), регионы для сравнения. Фильтры вопроса (период, регион, типы учреждений,
форматы) берутся у роутера (rag_tool/router.py) — те же, по которым интерфейс строит дашборд под ответом, поэтому
число в ответе и итог дашборда совпадают. Запрос собирает код (Build); значения подставляются литералами, но только
проверенные: регионы и типы — из базы, форматы — числа, слова для поиска — только буквы, цифры, пробел и дефис.
Если ни один шаблон не подходит (template = "none"), отвечает подход 1 (llm_sql.Solve): модель пишет SQL сама.

Поиск по тексту (Pattern): каждое слово названия обрезается до основы (Stem: окончание из гласных, й, ь), между
словами — «%»: «Движение первых» → '%движен% первых%'. Так находятся все формы («Движения первых», «Движением
первых»); модель в подходе 1 писала фразу как в вопросе и находила вчетверо меньше постов (11 346 вместо 48 850).

Рейтинг регионов на 10 тыс. несовершеннолетних считает код после запроса (численность — rag_tool/app/map/minors.csv,
Росстат на 1 января 2024 г.): в базе её нет.

    python rag_tool/sql/templates.py "Сколько мероприятий провело Движение первых?"   # нужны Ollama и база
    python rag_tool/sql/templates.py --selftest
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_sql  # noqa: E402
from llm_sql import ROOT, Answer, llm  # noqa: E402

MINORS = ROOT / 'rag_tool' / 'app' / 'map' / 'minors.csv'
TYPES = ['школа', 'детсад', 'школа_детсад', 'объединение при школе', 'объединение при детсаде', 'колледж', 'вуз']
GRAINS = ['all', 'year', 'month', 'day']
MEASURES = ['events', 'publics', 'per_minors']
MAX_LIMIT = 100
RANKINGS = {'by_region', 'by_city', 'top_publics'}

# пул шаблонов: id -> что считает (для модели); параметры — в SCHEMA. Все шаблоны учитывают фильтры вопроса
TEMPLATES = {
    'total': 'one row: the number of events and the number of institutions (publics) that held them. '
             'Questions "how many events / schools / universities …" without a breakdown, also for a period '
             '("с 2023 по 2025", "since 2024").',
    'by_time': 'events over time: one row per year, month or day (grain). Questions about change over time, '
               'trends, peaks, which month or year had the most, by year, by month.',
    'share': 'share of war-related events among all posts of the institutions: overall (grain "all") or per year '
             'or month. Questions about the share or proportion of war-related posts.',
    'by_region': 'ranking of regions: events, institutions and events per 10,000 minors (children 0–17) of each '
                 'region, ordered by measure, top limit rows. Which regions most or least; per capita or per '
                 'child → measure "per_minors". To compare named regions, list them in regions.',
    'by_city': 'ranking of cities: events and institutions per city, top limit rows. Which cities most.',
    'by_type': 'events and institutions per institution type (schools, kindergartens, colleges, universities…). '
               'Which type of institution held more.',
    'by_type_time': 'events per institution type and year or month (grain). How schools and colleges changed, '
                    'comparing types over time.',
    'by_format': 'events per event format (gifts, camouflage nets, humanitarian aid, meetings with veterans, '
                 'museums, concerts, lessons, other). Only when the question asks which formats or kinds of events '
                 'there were; a format or topic named in the question is a filter, not a reason for by_format.',
    'by_format_time': 'events per format and year or month (grain). Only when the question asks how the formats '
                      'changed relative to each other; the change of one topic over time is by_time.',
    'top_publics': 'ranking of individual institutions (publics) by events, top limit rows. Questions that ask '
                   'for the institutions themselves: which schools, colleges or universities held the most.',
}

PICK = """You choose a query template for a question about war-related events (the war in Ukraine) in VK publics of \
Russian schools, kindergartens, colleges and universities, 2022 – June 2026. An event is one post about a \
war-related activity; a public is one institution. Answer with JSON.

Filters of the question (period, one region, institution types, event formats) are applied to every template \
automatically: do not repeat them. Event formats are: gifts for soldiers (letters, parcels), camouflage nets and \
trench candles, humanitarian aid, meetings with war participants (СВО), museums and exhibitions, concerts, lessons \
and class hours (уроки мужества, Разговоры о важном), other.

Templates:
{templates}
- none: no template fits (anything else: post length, words, comparisons the templates cannot make). Another \
method will answer.

Parameters (use defaults when the question does not need them):
- grain: "year", "month" or "day" for time templates; "all" for one overall number (share). Default "month" for \
by_time, "year" for by_type_time and by_format_time, "all" for share.
- measure: what to rank by_region by: "events" (default), "publics" (number of institutions), "per_minors" (per \
capita, per child, relative to population).
- limit: number of rows in a ranking; 20 if the question gives no number; 0 for templates that are not rankings.
- order: "desc" for most (default), "asc" for least.
- mentions: names and topics that must be searched for in post texts because no filter covers them: movements \
and organisations (Юнармия, Движение первых, Орлята России), campaigns and events (Бессмертный полк, Парта героя, \
Георгиевская ленточка), objects narrower than a format (окопные свечи). Write them in Russian, as posts would write them. \
Never a format or what a format already covers (gifts, letters and parcels for soldiers, camouflage nets, \
humanitarian aid, meetings with war participants, concerts, lessons, уроки мужества), never СВО, war, soldiers or \
the front (every post is about the war), never types, regions or dates. Usually empty.
- mentions_any: true if a post must mention any of several mentions, false if all of them.
- regions: only when the question compares two or more named regions; otherwise empty.

Examples:
"Сколько мероприятий провели детские сады в 2023 году?" → {{"template": "total", "grain": "all", "measure": \
"events", "limit": 0, "order": "desc", "mentions": [], "mentions_any": false, "regions": []}}
"Сколько вузов писали о письмах солдатам?" → {{"template": "total", "grain": "all", "measure": "publics", \
"limit": 0, "order": "desc", "mentions": [], "mentions_any": false, "regions": []}}
"В каком году было больше всего встреч с участниками СВО?" → {{"template": "by_time", "grain": "year", \
"measure": "events", "limit": 0, "order": "desc", "mentions": [], "mentions_any": false, "regions": []}}
"Как менялась доля постов о войне у колледжей по месяцам?" → {{"template": "share", "grain": "month", \
"measure": "events", "limit": 0, "order": "desc", "mentions": [], "mentions_any": false, "regions": []}}
"В каких 10 регионах меньше всего мероприятий на душу населения?" → {{"template": "by_region", "grain": "all", \
"measure": "per_minors", "limit": 10, "order": "asc", "mentions": [], "mentions_any": false, "regions": []}}
"Где чаще упоминают Парту героя: в Татарстане или в Башкирии?" → {{"template": "by_region", "grain": "all", \
"measure": "events", "limit": 0, "order": "desc", "mentions": ["Парта героя"], "mentions_any": false, \
"regions": ["Республика Татарстан", "Республика Башкортостан"]}}
"Каких форматов были мероприятия с участием «Орлят России»?" → {{"template": "by_format", "grain": "all", \
"measure": "events", "limit": 0, "order": "desc", "mentions": ["Орлята России"], "mentions_any": false, \
"regions": []}}
"Which universities held the most war-related events?" → {{"template": "top_publics", "grain": "all", "measure": \
"events", "limit": 20, "order": "desc", "mentions": [], "mentions_any": false, "regions": []}}
"Какие школы Москвы чаще всех встречались с участниками СВО?" → {{"template": "top_publics", "grain": "all", \
"measure": "events", "limit": 20, "order": "desc", "mentions": [], "mentions_any": false, "regions": []}}
"Сколько школ Крыма провели уроки мужества в 2025 году?" → {{"template": "total", "grain": "all", "measure": \
"publics", "limit": 0, "order": "desc", "mentions": [], "mentions_any": false, "regions": []}}
"Какая средняя длина постов о войне?" → {{"template": "none", "grain": "all", "measure": "events", "limit": 0, \
"order": "desc", "mentions": [], "mentions_any": false, "regions": []}}"""

SCHEMA = {'type': 'object', 'properties': {
    'template': {'type': 'string', 'enum': list(TEMPLATES) + ['none']},
    'grain': {'type': 'string', 'enum': GRAINS}, 'measure': {'type': 'string', 'enum': MEASURES},
    'limit': {'type': 'integer'}, 'order': {'type': 'string', 'enum': ['desc', 'asc']},
    'mentions': {'type': 'array', 'items': {'type': 'string'}}, 'mentions_any': {'type': 'boolean'},
    'regions': {'type': 'array', 'items': {'type': 'string'}}},
    'required': ['template', 'grain', 'measure', 'limit', 'order', 'mentions', 'mentions_any', 'regions']}


def Pick(question, model=llm_sql.SQL_MODEL):
    """Вопрос -> (параметры шаблона по SCHEMA, секунды)."""
    templates = '\n'.join(f'- {k}: {v}' for k, v in TEMPLATES.items())
    reply, stats = llm.Json([{'role': 'system', 'content': PICK.format(templates=templates)},
                             {'role': 'user', 'content': question}], SCHEMA, num_predict=150, model=model)
    return reply, stats['seconds']


# ---------- поиск по тексту ----------

def Stem(word):
    # основа слова: без окончания из гласных, й, ь (движение → движен, юнармия → юнарм, бессмертный → бессмертн);
    # основа короче 4 букв не обрезается (полк, сво); слово на согласную остаётся как есть (первых)
    word = word.lower()
    for n in (2, 1):  # сначала две буквы окончания, если основа выходит короче 4 — одна (героя → геро)
        stem = re.sub(f'[аеёиоуыэюяйь]{{1,{n}}}$', '', word)
        if len(stem) >= 4:
            return stem
    return word


def Pattern(mention):
    """Название -> шаблон ILIKE: '%движен% первых%'. Только буквы, цифры, пробел и дефис (никаких кавычек и %)."""
    words = re.findall(r'[\w-]+', mention.replace('_', ' '))
    words = [Stem(w) for w in words if w.strip('-')]
    return '%' + '% '.join(words) + '%' if words else ''


# слова, которые есть почти в каждом посте или покрыты фильтрами: поиск по ним только испортил бы число
# (модель искала «СВО» в вопросе о встречах с участниками СВО: '%сво%' находит и «свой»)
# (по началу слова: «солдатам» — тоже «солдат»)
GENERIC = ('сво', 'войн', 'военн', 'солдат', 'фронт', 'бойц', 'спецоперац', 'арми', 'геро', 'участник', 'ветеран',
           'мероприят', 'урок', 'подар', 'письм', 'посылк', 'пакет', 'гуманитар', 'гумпомощ', 'помощ', 'сбор',
           'концерт', 'выставк', 'музе', 'маскир', 'сети', 'сеть', 'сетей', 'занят', 'школ', 'детск', 'колледж',
           'студент')


def Specific(mention):
    # название годится для поиска: в нём есть кириллица (посты по-русски) и хоть одно слово из 4+ букв не из GENERIC
    words = [w for w in re.findall(r'[а-яё]+', mention.lower()) if len(w) >= 4 or w == mention.lower()]
    return any(not w.startswith(GENERIC) for w in words)


# ---------- сборка запроса ----------

def Quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def Where(route, mentions=(), mentions_any=False, regions=()):
    """Фильтры вопроса -> условия на events e и publics p. regions (сравнение регионов) заменяет регион роутера."""
    conditions = []
    if route.date_from:
        conditions.append(f'e.post_date >= {Quote(route.date_from)}')
    if route.date_to:
        conditions.append(f'e.post_date <= {Quote(route.date_to)}')
    if route.institution_types:
        conditions.append('p.institution_type IN (' + ', '.join(map(Quote, route.institution_types)) + ')')
    regions = list(regions) or list(route.regions)  # регион роутера или регионы группы
    if regions:
        conditions.append('p.region IN (' + ', '.join(map(Quote, regions)) + ')')
    if route.formats:
        conditions.append('e.formats && ARRAY[' + ', '.join(str(int(f)) for f in route.formats) + ']::smallint[]')
    patterns = [p for p in (Pattern(m) for m in mentions) if p]
    if patterns:
        text = f" {'OR' if mentions_any else 'AND'} ".join(f'e.post_text ILIKE {Quote(p)}' for p in patterns)
        conditions.append(f'({text})' if len(patterns) > 1 else text)
    return conditions


def WhereSql(conditions):
    return ('WHERE ' + ' AND '.join(conditions)) if conditions else ''


def Period(grain, column):
    # единица времени -> (выражение, имя столбца)
    if grain == 'year':
        return f'extract(year FROM {column})::int', 'year'
    if grain == 'day':
        return f'{column}::date', 'day'
    return f"date_trunc('month', {column})::date", 'month'


def ShareSql(route, conditions, grain):
    # доля мероприятий среди всех постов: числитель — мероприятия по всем фильтрам (из events), знаменатель — все
    # посты тех же пабликов (posts_monthly; форматы и поиск по тексту к нему не относятся) за тот же период
    posts = []
    if route.date_from:
        posts.append(f"m.month >= date_trunc('month', {Quote(route.date_from)}::date)")
    if route.date_to:
        posts.append(f'm.month <= {Quote(route.date_to)}::date')
    posts += [c for c in conditions if c.startswith('p.')]
    if grain == 'all':
        return (f'WITH ev AS (SELECT count(*) AS events FROM events e JOIN publics p USING (owner_id) '
                f'{WhereSql(conditions)}), po AS (SELECT sum(m.n_posts) AS posts FROM posts_monthly m '
                f'JOIN publics p USING (owner_id) {WhereSql(posts)}) '
                f'SELECT ev.events, po.posts, round(ev.events::numeric / nullif(po.posts, 0), 3) AS share FROM ev, po')
    grain = 'year' if grain == 'year' else 'month'
    ev, name = Period(grain, 'e.post_date')
    po, _ = Period(grain, 'm.month')
    return (f'WITH ev AS (SELECT {ev} AS {name}, count(*) AS events FROM events e JOIN publics p USING (owner_id) '
            f'{WhereSql(conditions)} GROUP BY 1), '
            f'po AS (SELECT {po} AS {name}, sum(m.n_posts) AS posts FROM posts_monthly m JOIN publics p '
            f'USING (owner_id) {WhereSql(posts)} GROUP BY 1) '
            f'SELECT po.{name}, coalesce(ev.events, 0) AS events, po.posts, '
            f'round(coalesce(ev.events, 0)::numeric / nullif(po.posts, 0), 3) AS share '
            f'FROM po LEFT JOIN ev USING ({name}) ORDER BY 1')


def Build(template, params, route):
    """Шаблон, параметры и фильтры вопроса -> SQL (схема dash)."""
    conditions = Where(route, params['mentions'], params['mentions_any'], params['regions'])
    where = WhereSql(conditions)
    base = 'FROM events e JOIN publics p USING (owner_id)'
    order = 'ASC' if params['order'] == 'asc' else 'DESC'
    limit = f" LIMIT {params['limit']}" if params['limit'] else ''
    grain = params['grain']
    if template == 'total':
        return f'SELECT count(*) AS events, count(DISTINCT e.owner_id) AS publics {base} {where}'
    if template == 'by_time':
        period, name = Period(grain if grain != 'all' else 'month', 'e.post_date')
        return f'SELECT {period} AS {name}, count(*) AS events {base} {where} GROUP BY 1 ORDER BY 1'
    if template == 'share':
        return ShareSql(route, conditions, grain)
    if template == 'by_region':
        conditions.append('p.region IS NOT NULL')
        # на 10 тыс. несовершеннолетних — после запроса (PerMinors), поэтому здесь без сортировки по мере и LIMIT
        tail = '' if params['measure'] == 'per_minors' else \
            f" ORDER BY {'publics' if params['measure'] == 'publics' else 'events'} {order}{limit}"
        return (f'SELECT p.region, count(*) AS events, count(DISTINCT e.owner_id) AS publics {base} '
                f'{WhereSql(conditions)} GROUP BY 1{tail}')
    if template == 'by_city':
        conditions.append('p.city_name IS NOT NULL')
        return (f'SELECT p.city_name, p.region, count(*) AS events, count(DISTINCT e.owner_id) AS publics {base} '
                f'{WhereSql(conditions)} GROUP BY 1, 2 ORDER BY 3 {order}{limit}')
    if template == 'by_type':
        return (f'SELECT p.institution_type, count(*) AS events, count(DISTINCT e.owner_id) AS publics {base} '
                f'{where} GROUP BY 1 ORDER BY 2 DESC')
    if template == 'by_type_time':
        period, name = Period(grain if grain != 'all' else 'year', 'e.post_date')
        return (f'SELECT {period} AS {name}, p.institution_type, count(*) AS events {base} {where} '
                f'GROUP BY 1, 2 ORDER BY 1, 3 DESC')
    if template in ('by_format', 'by_format_time'):
        formats = f'{base} CROSS JOIN LATERAL unnest(e.formats) AS u(format_id) JOIN formats f USING (format_id)'
        if template == 'by_format':
            return f'SELECT f.name_ru AS format, count(*) AS events {formats} {where} GROUP BY 1 ORDER BY 2 DESC'
        period, name = Period(grain if grain != 'all' else 'year', 'e.post_date')
        return (f'SELECT {period} AS {name}, f.name_ru AS format, count(*) AS events {formats} {where} '
                f'GROUP BY 1, 2 ORDER BY 1, 3 DESC')
    if template == 'top_publics':
        return (f'SELECT p.public_name, p.institution_type, p.region, count(*) AS events {base} {where} '
                f'GROUP BY e.owner_id, 1, 2, 3 ORDER BY 4 {order}{limit or " LIMIT 20"}')
    raise ValueError(f'unknown template {template}')


def PerMinors(data, params):
    # мероприятия на 10 тыс. несовершеннолетних по региону, сортировка и обрезка — в коде (численности нет в базе)
    minors = pd.read_csv(MINORS).set_index('region').minors
    data = data[data.region.isin(minors.index)].copy()
    data['per_10k_minors'] = (data.events / data.region.map(minors) * 10_000).round(1)
    data = data[['region', 'per_10k_minors']]  # только мера рейтинга: со столбцом events ответ называл его
    data = data.sort_values('per_10k_minors', ascending=params['order'] == 'asc')
    return data.head(params['limit']) if params['limit'] else data


# известные названия, которые модель иногда не выносит в mentions (в вопросе про Юнармию mentions был пуст, и ответ
# назвал число всех мероприятий): если они есть в вопросе, код добавляет их сам
KNOWN = {r'юнарм': 'Юнармия', r'движени\w*\s+перв': 'Движение первых', r'орлят': 'Орлята России',
         r'бессмертн\w*\s+полк': 'Бессмертный полк', r'парт\w*\s+геро': 'Парта героя',
         r'георгиевск\w*\s+лент': 'Георгиевская ленточка', r'окопн\w*\s+свеч': 'окопные свечи',
         r'разговор\w*\s+о\s+важном': 'Разговоры о важном'}


def Known(question, mentions):
    # mentions модели + известные названия из вопроса, которых в них нет (по основе первого слова)
    mentions = list(mentions)
    have = ' '.join(Pattern(m) for m in mentions)
    for pattern, name in KNOWN.items():
        if re.search(pattern, question.lower()) and Pattern(name).split('%')[1] not in have:
            mentions.append(name)
    return mentions


def Clean(template, reply, known_regions, question=''):
    """Ответ модели -> проверенные параметры: числа в пределах, регионы — из базы (router.Region)."""
    import router
    params = {'grain': reply.get('grain') if reply.get('grain') in GRAINS else 'all',
              'measure': reply.get('measure') if reply.get('measure') in MEASURES else 'events',
              'order': 'asc' if reply.get('order') == 'asc' else 'desc',
              'mentions': Known(question, [m for m in (str(m).strip() for m in reply.get('mentions') or [])
                                           if Specific(m)])[:5],
              'mentions_any': bool(reply.get('mentions_any'))}
    try:
        params['limit'] = max(0, min(int(reply.get('limit') or 0), MAX_LIMIT))
    except (TypeError, ValueError):
        params['limit'] = 0
    regions = [router.Region(str(r), known_regions) for r in reply.get('regions') or []]
    params['regions'] = sorted({r for r in regions if r})
    if len(params['regions']) < 2:  # один регион — фильтр роутера, а не сравнение
        params['regions'] = []
    if template in RANKINGS and not params['limit'] and not params['regions']:
        params['limit'] = 20  # без числа в вопросе — 20 строк, а не все регионы (иначе ответ видит только сводку)
    return params


def Solve(question, conn, route, known_regions, retries=llm_sql.RETRIES):
    """Вопрос и фильтры роутера -> Answer. Шаблон не подошёл (или запрос по шаблону не выполнился) — подход 1.
    У Answer: approach 2 и template, если ответил шаблон; approach 1 — если модель писала SQL сама."""
    import psycopg
    start = time.time()
    reply, llm_seconds = Pick(question)
    template = reply.get('template') if reply.get('template') in TEMPLATES else 'none'
    params = Clean(template, reply, known_regions, question) if template != 'none' else {}
    log = {'question': question, 'template': template, 'params': params, 'llm_seconds': llm_seconds}
    if template != 'none':
        answer = Answer(question, title=template)
        answer.approach, answer.template, answer.params = 2, template, params
        try:
            answer.sql = Build(template, params, route)
            answer.data, answer.truncated = llm_sql.Run(conn, llm_sql.Check(answer.sql))
            if template == 'by_region' and params['measure'] == 'per_minors':
                answer.data = PerMinors(answer.data, params)
            if template in ('by_format', 'by_format_time'):
                # общее число мероприятий для ответа текстом: сумма строк по форматам больше него
                where = WhereSql(Where(route, params['mentions'], params['mentions_any'], params['regions']))
                answer.total, _ = llm_sql.Run(conn, f'SELECT count(*) AS events FROM events e JOIN publics p '
                                                    f'USING (owner_id) {where}')
                answer.total = int(answer.total.events.iloc[0])
            answer.attempts = [{'sql': answer.sql, 'error': '', 'llm_seconds': llm_seconds}]
            answer.seconds = round(time.time() - start, 1)
            print('sql_template', json.dumps({**log, 'seconds': answer.seconds}, ensure_ascii=False), flush=True)
            return answer
        except (ValueError, psycopg.Error) as e:  # ошибка в шаблоне — запасной вариант, ошибка в журнале
            log['error'] = str(e).strip().split('\n')[0]
    print('sql_template', json.dumps({**log, 'fallback': True}, ensure_ascii=False), flush=True)
    answer = llm_sql.Solve(question, conn, retries=retries, region=route.regions if len(route.regions) > 1 else route.region)
    answer.approach, answer.template, answer.params = 1, '', {}
    answer.seconds = round(time.time() - start, 1)
    return answer


# проверка (в Space: SQL_SELFTEST=1 вместе с вопросами llm_sql.SELFTEST); вопросов нет среди примеров PICK
SELFTEST = ['Сколько мероприятий провели детские сады в 2023 году?',
            'Как менялось число мероприятий про окопные свечи по месяцам?',
            'Топ-5 регионов по числу школ с мероприятиями',
            'Сравни число мероприятий школ и колледжей по годам',
            'How many universities posted about gifts for soldiers?',
            'сколько встреч с участниками сво прошло в самарской области с 2023 по 2025',
            'сколько мероприятий о войне провела юнармия',
            'сколько мероприятий провело Движение первых и каких форматов были эти мероприятия',
            'В каких регионах больше всего мероприятий на 10 тысяч детей?',
            'Какая доля постов вузов была о войне в 2024 году?',
            'Какие колледжи провели больше всего уроков мужества?',
            'В каких городах Татарстана больше всего мероприятий?',
            'Сколько слов в среднем в постах о концертах?',
            'сколько мероприятий провела юнармия в школах на приграничных с украиной регионах?']

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('questions', nargs='*')
    parser.add_argument('--selftest', action='store_true', help='вопросы из SELFTEST')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / 'rag_tool'))
    import router
    with llm_sql.ReaderConnect() as conn:
        known = [r for (r,) in conn.execute('SELECT DISTINCT region FROM dash.publics WHERE region IS NOT NULL')]
        for question in args.questions + (SELFTEST if args.selftest else []):
            route = router.Ask(question, known)
            answer = Solve(question, conn, route, known)
            print(f'\n{question}\n  роутер: {route}\n  подход {answer.approach}, шаблон {answer.template or "—"} '
                  f'{answer.params}  ({answer.seconds} с)\n{answer.sql}')
            if answer.error:
                print('ОШИБКА:', answer.error)
            else:
                print(answer.data.head(10).to_string(index=False))
                text, seconds = llm_sql.Explain(answer, total=answer.total)
                print(f'{text}  ({seconds} с)', flush=True)
