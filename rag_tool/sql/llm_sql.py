"""Эксперимент 1, подход 1: языковая модель пишет SQL по вопросу, описанию таблиц и нескольким примерам.

Модель видит только схему dash (database/dash_views.sql): паблики итогового датасета без оккупированных регионов,
кроме Крыма, их события, посты по месяцам и названия форматов. Запрос модели проверяется (один оператор SELECT/WITH,
без обращений к другим схемам и системным функциям) и выполняется в транзакции только для чтения с
search_path = dash и ограничением времени; результат обрезается до MAX_ROWS строк. Если база вернула ошибку, модель
получает её и один раз исправляет запрос (RETRIES).

Регион, который роутер нашёл в вопросе и свёл к названию из базы (router.Region), передаётся модели строкой после
вопроса («Region in the database: …»): сама модель угадывает его подстрокой и ошибается (ILIKE '%самара%' не находит
«Самарская область» — 0 вместо 3 109).

По результату запроса модель вторым вызовом пишет короткий ответ текстом на языке интерфейса
(Explain). Маленький результат (до EXPLAIN_ROWS строк) она видит целиком, большой — только сводкой, которую считает
код (Facts: суммы, наибольшее и наименьшее значения, суммы по годам для рядов по месяцам): складывать числа сама
модель ошибается.

Модель — та же, что в подходе B поиска по фото (Ollama, вызов — rag_tool/llm.py; другую модель для SQL можно
задать в SQL_MODEL). Ollama есть только в Space, на Mac (macOS 13) она не запускается.

    python rag_tool/sql/llm_sql.py "Сколько событий провели детские сады в 2023 году?"
    python rag_tool/sql/llm_sql.py --selftest      # вопросы из SELFTEST + время (в Space: переменная SQL_SELFTEST=1)
"""
import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / '.env')
sys.path.insert(0, str(ROOT / 'rag_tool'))
import llm  # noqa: E402

SQL_MODEL = os.environ.get('SQL_MODEL') or llm.LLM_MODEL
MAX_ROWS = 1000
TIMEOUT = '60s'  # на один запрос к базе
RETRIES = 2  # сколько раз модель исправляет запрос по ошибке базы (с одной попыткой порядок JOIN/WHERE не исправлялся)
EXPLAIN_ROWS = 20  # результат длиннее модель видит только сводкой (Facts)

TABLES = """PostgreSQL tables (read-only). War-related events in VK publics of Russian educational institutions, \
4 January 2022 – 22 June 2026.

publics — one row per VK public; a public counts as one institution.
  owner_id bigint (key), public_name text, institution_type text, region text (NULL for ~0.2% of publics),
  city_name text, n_events int (number of events of the public)
  institution_type values: 'школа' (school), 'детсад' (kindergarten), 'школа_детсад' (school with kindergarten),
    'объединение при школе' (group at a school: student council, museum, club…), 'объединение при детсаде',
    'колледж' (college), 'вуз' (university). "Schools" means only 'школа' unless the question says otherwise.
  region values are Russian names of federal subjects, e.g. 'город Москва', 'Московская область',
    'Республика Татарстан', 'Краснодарский край', 'Республика Крым', 'город Санкт-Петербург',
    'Ханты-Мансийский автономный округ - Югра'. If the question is followed by "Region in the database: X", filter
    with p.region = 'X' exactly; if by "Regions in the database: X, Y, …", with p.region IN (X, Y, …). Otherwise match a region with ILIKE on the stem of its name without the ending
    ('%татарстан%', Самарская → '%самарск%', Пермский край → '%пермск%').

events — one row per event; an event is one VK post about a war-related activity.
  id text (key), owner_id bigint (→ publics), post_date date, formats int[] (event formats, a post can have
  several; empty for a few posts), post_text text (Russian)

formats — names of the event formats: format_id int, name_ru text, name_en text
  1 gifts for soldiers (letters, parcels), 2 camouflage nets, trench candles and other handmade items for the army,
  3 humanitarian aid collections, 4 meetings with war participants (SVO veterans), 5 museums and exhibitions,
  6 concerts, 7 lessons and class hours, 8 other
  Count events of a format with: WHERE 2 = ANY(e.formats). Per format: CROSS JOIN LATERAL unnest(e.formats) AS f(format_id).

posts_monthly — all posts (war-related or not) of each public per month: owner_id bigint, month date
  (first day of month), n_posts int (all posts), n_events int (events). Use it for shares of events among all posts.

Rules:
- Write one PostgreSQL SELECT query (WITH is allowed). Only these four tables. No comments.
- Clause order: SELECT … FROM … all JOINs (also CROSS JOIN LATERAL) … WHERE … GROUP BY … ORDER BY … LIMIT. \
Never put a JOIN after WHERE.
- Give columns short English snake_case names (month, year, region, institution_type, format, events, publics, share).
- Time series: group by date_trunc('month', post_date)::date AS month (or extract(year …)::int AS year), order by time.
- Rankings: order by the number descending and LIMIT (20 if the question gives no number).
- Shares as a fraction 0–1, rounded to 3 decimals; averages rounded to 1 decimal.
- For names of formats join formats and return name_ru AS format.
- Movements and organisations (Юнармия, Движение первых, Орлята России, Бессмертный полк…) and other topics that \
are not a column: count events whose post_text mentions them, with ILIKE on the stem ('%юнарм%', '%орлят%'). \
Russian words change their endings (Движение / Движения / Движением первых), so never search for a phrase as it is \
written in the question: cut every word that changes to its stem and put % after it: Движение первых → \
'%движени% первых%', Бессмертный полк → '%бессмертн% полк%'. Never compare public_name or post_text with =; \
for names use ILIKE on the stem too.
- If the question cannot be answered from these tables, return sql = "" and say why in title."""

# примеры для модели (few-shot); в тестовый набор эксперимента эти вопросы не входят
EXAMPLES = [
    ('Сколько всего событий в данных?',
     {'title': 'Число событий',
      'sql': 'SELECT count(*) AS events FROM events'}),
    ('Как менялось число событий в детских садах по месяцам?',
     {'title': 'События детских садов по месяцам',
      'sql': "SELECT date_trunc('month', e.post_date)::date AS month, count(*) AS events FROM events e "
             "JOIN publics p USING (owner_id) WHERE p.institution_type = 'детсад' GROUP BY 1 ORDER BY 1"}),
    ('Which 10 regions had the most camouflage net events in 2024?',
     {'title': 'Top 10 regions by camouflage net events, 2024',
      'sql': "SELECT p.region, count(*) AS events FROM events e JOIN publics p USING (owner_id) "
             "WHERE 2 = ANY(e.formats) AND e.post_date >= '2024-01-01' AND e.post_date < '2025-01-01' "
             "AND p.region IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 10"}),
    ("Сколько событий каждого формата было в школах Татарстана?\n\nRegion in the database: 'Республика Татарстан'",
     {'title': 'События школ Татарстана по форматам',
      'sql': "SELECT f.name_ru AS format, count(*) AS events FROM events e JOIN publics p USING (owner_id) "
             "CROSS JOIN LATERAL unnest(e.formats) AS u(format_id) JOIN formats f ON f.format_id = u.format_id "
             "WHERE p.institution_type = 'школа' AND p.region = 'Республика Татарстан' GROUP BY 1 ORDER BY 2 DESC"}),
    ('Какая доля постов колледжей была про войну в каждом году?',
     {'title': 'Доля событий среди всех постов колледжей по годам',
      'sql': "SELECT extract(year FROM m.month)::int AS year, round(sum(m.n_events)::numeric / "
             "nullif(sum(m.n_posts), 0), 3) AS share FROM posts_monthly m JOIN publics p USING (owner_id) "
             "WHERE p.institution_type = 'колледж' GROUP BY 1 ORDER BY 1"}),
    ('Каких форматов были мероприятия «Орлят России» в детских садах?',
     {'title': 'Форматы мероприятий детсадов, где упоминаются «Орлята России»',
      'sql': "SELECT f.name_ru AS format, count(*) AS events FROM events e JOIN publics p USING (owner_id) "
             "CROSS JOIN LATERAL unnest(e.formats) AS u(format_id) JOIN formats f ON f.format_id = u.format_id "
             "WHERE p.institution_type = 'детсад' AND e.post_text ILIKE '%орлят%' GROUP BY 1 ORDER BY 2 DESC"}),
    ('Сколько школ и детских садов провели хотя бы одну встречу с участниками СВО?',
     {'title': 'Учреждения со встречами с участниками СВО',
      'sql': "SELECT p.institution_type, count(DISTINCT e.owner_id) AS publics FROM events e "
             "JOIN publics p USING (owner_id) WHERE 4 = ANY(e.formats) AND p.institution_type IN ('школа', 'детсад') "
             "GROUP BY 1 ORDER BY 2 DESC"}),
]

SCHEMA = {'type': 'object', 'properties': {'title': {'type': 'string'}, 'sql': {'type': 'string'}},
          'required': ['title', 'sql']}

# что модели нельзя: другие схемы (public.events обошло бы фильтр регионов), системные каталоги и функции
FORBIDDEN = re.compile(r'\b(public|pg_catalog|information_schema|dash)\s*\.|\bpg_\w+\s*\(|\b(set_config|current_setting|'
                       r'dblink\w*|lo_\w+|copy|into)\b', re.IGNORECASE)

SELFTEST = ['Сколько событий провели детские сады в 2023 году?',
            'Как менялось число событий про окопные свечи по месяцам?',
            'Топ-5 регионов по числу школ с событиями',
            'Сравни число событий школ и колледжей по годам',
            'How many universities posted about gifts for soldiers?',
            # регион: без подсказки роутера и с ней (ответ 3 109)
            ('сколько встреч с участниками сво прошло в самарской области с 2023 по 2025', None),
            ('сколько встреч с участниками сво прошло в самарской области с 2023 по 2025', 'Самарская область'),
            'сколько мероприятий о войне провела юнармия',
            'сколько военных мероприятий провело Движение первых',
            'сколько мероприятий провело Движение первых и каких форматов были эти мероприятия']


@dataclass
class Answer:
    question: str
    title: str = ''
    sql: str = ''
    data: pd.DataFrame | None = None
    error: str = ''
    truncated: bool = False
    attempts: list = field(default_factory=list)  # [{'sql', 'error', 'llm_seconds'}] по попыткам
    seconds: float = 0.0  # всего: модель + база
    approach: int = 1  # 1 — SQL пишет модель, 2 — шаблон (templates.py)
    template: str = ''  # шаблон подхода 2
    params: dict = field(default_factory=dict)  # его параметры
    total: int | None = None  # общее число мероприятий, если в результате только разбивка (шаблоны по форматам)


def FixHint(error):
    # подсказка к частой ошибке: маленькая модель ставит JOIN после WHERE, склеивая два примера
    if 'syntax error' in error.lower():
        return ('Check the clause order: SELECT … FROM … all JOINs (also CROSS JOIN LATERAL) … WHERE … GROUP BY … '
                'ORDER BY … LIMIT.\n')
    return ''


def Messages(question, fixes=(), region=None):
    messages = [{'role': 'system', 'content': TABLES}]
    for q, a in EXAMPLES:
        messages += [{'role': 'user', 'content': q},
                     {'role': 'assistant', 'content': json.dumps(a, ensure_ascii=False)}]
    if isinstance(region, (list, tuple)):  # группа регионов (router.GROUPS)
        hint = '\n\nRegions in the database: ' + ', '.join(f"'{r}'" for r in region)
    else:
        hint = f"\n\nRegion in the database: '{region}'" if region else ''
    messages.append({'role': 'user', 'content': question + hint})
    for sql, error in fixes:
        messages += [{'role': 'assistant', 'content': json.dumps({'title': '', 'sql': sql}, ensure_ascii=False)},
                     {'role': 'user', 'content': f'The query failed: {error}\n{FixHint(error)}Fix it. Answer with the same JSON.'}]
    return messages


def Ask(question, fixes=(), model=SQL_MODEL, region=None):
    """Вопрос -> ({'title', 'sql'}, секунды). fixes — прошлые попытки с ошибками базы; region — регион из базы,
    найденный роутером."""
    answer, stats = llm.Json(Messages(question, fixes, region), SCHEMA, num_predict=600, model=model)
    return {'title': str(answer.get('title', '')).strip(), 'sql': str(answer.get('sql', '')).strip()}, \
        stats['seconds']


def Check(sql):
    # один оператор SELECT/WITH без запрещённого; возвращает запрос без «;» в конце или поднимает ValueError
    sql = re.sub(r'--[^\n]*', ' ', sql).strip().rstrip(';').strip()
    if not sql:
        raise ValueError('empty query')
    if ';' in sql:
        raise ValueError('only one statement is allowed')
    if not re.match(r'(?is)^\s*(select|with)\b', sql):
        raise ValueError('the query must start with SELECT or WITH')
    bad = FORBIDDEN.search(sql)
    if bad:
        raise ValueError(f'not allowed: {bad.group(0)}')
    return sql


def Run(conn, sql):
    """Запрос модели -> (DataFrame, обрезан ли). Только чтение, схема dash, ограничение времени."""
    with conn.transaction():
        conn.execute('SET TRANSACTION READ ONLY')
        conn.execute('SET LOCAL search_path = dash')
        conn.execute(f"SET LOCAL statement_timeout = '{TIMEOUT}'")
        cur = conn.execute(f'SELECT * FROM ({sql}\n) AS answer LIMIT {MAX_ROWS + 1}')
        rows = cur.fetchall()
        data = pd.DataFrame(rows[:MAX_ROWS], columns=[d.name for d in cur.description])
    # numeric из базы приходит как Decimal: в числа, иначе pandas считает столбец текстом
    for column in data.columns:
        if data[column].map(lambda v: isinstance(v, Decimal)).any():
            data[column] = pd.to_numeric(data[column], errors='coerce')
    return data, len(rows) > MAX_ROWS


def Solve(question, conn, retries=RETRIES, region=None):
    """Вопрос -> Answer: модель пишет SQL, база выполняет; при ошибке модель исправляет запрос (retries раз).
    region — название региона из базы, если роутер нашёл его в вопросе."""
    import psycopg
    result, fixes, start = Answer(question), [], time.time()
    for _ in range(retries + 1):
        reply, llm_seconds = Ask(question, fixes, region=region)
        result.title, result.sql = reply['title'], reply['sql']
        attempt = {'sql': reply['sql'], 'error': '', 'llm_seconds': llm_seconds}
        result.attempts.append(attempt)
        if not reply['sql']:
            result.error = 'no_sql'  # модель решила, что ответить нельзя (причина — в title)
            break
        try:
            result.data, result.truncated = Run(conn, Check(reply['sql']))
            result.error = ''
            break
        except (ValueError, psycopg.Error) as e:
            message = str(e).strip().split('\n')[0]
            attempt['error'] = result.error = message
            fixes.append((reply['sql'], message))
    result.seconds = round(time.time() - start, 1)
    print('llm_sql', json.dumps({'question': question, 'region': region, 'error': result.error, 'seconds': result.seconds,
                                 'attempts': result.attempts}, ensure_ascii=False), flush=True)
    return result


EXPLAIN = """You get a question about war-related events in VK publics of Russian educational institutions and the \
SQL query that answers it with its result table. Write a short answer in {language}.

- answer: 1–3 sentences that answer the question directly with the key numbers: the total, the largest values, \
the peak or the trend. Use only numbers given to you (the table or the facts). Never add numbers up yourself.
- The data cover 4 January 2022 – 22 June 2026. 2026 has less than half a year: never call its lower number a \
decline; if you mention 2026, say that the year is not over.
- Numbers: {numbers}. Shares (0–1) as percentages with one decimal. Months as month and year.
- An event is one post about an activity related to the war in Ukraine; a public is one institution. {term}
- Never state a total that is not in the result. Counts per format do not add up to the number of events (a post \
can have several formats): do not sum them.
- Say exactly what the query counted: if it searched post texts for a word, say that the posts mention it \
(not that someone held the events); if it counted publics, say institutions, not events.
- Neutral tone; put the posts' own terms (СВО, "героев") in quotes."""

LANGUAGES = {'ru': ('Russian', 'spaces between thousands, e.g. 12 345',
                    'In Russian call events «мероприятия» (never «события») and institutions «учреждения» '
                    '(never «институты»).'),
             'en': ('English', 'commas between thousands, e.g. 12,345', 'Call them events.')}
EXPLAIN_SCHEMA = {'type': 'object', 'properties': {'answer': {'type': 'string'}}, 'required': ['answer']}


def Value(v):
    if isinstance(v, float) and not v.is_integer():
        return f'{v:.3f}'.rstrip('0')
    return str(int(v)) if isinstance(v, float) else str(v)


def Facts(data):
    """Сводка большого результата для модели: числа считает код, а не модель."""
    data = data.reset_index(drop=True)
    numeric = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c]) and c != 'year']
    time = next((c for c in data.columns if c in ('month', 'date', 'week', 'day')
                 or pd.api.types.is_datetime64_any_dtype(data[c])), None)
    if time:
        data[time] = pd.to_datetime(data[time])
    labels = [c for c in data.columns if c not in numeric]
    label = lambda row: ', '.join(row[c].strftime('%Y-%m') if c == time else Value(row[c]) for c in labels)
    lines = [f'{len(data)} rows, columns: {", ".join(data.columns)}']
    if time:
        lines.append(f'period: {data[time].min():%Y-%m} – {data[time].max():%Y-%m}')
    for c in numeric:
        values = data[c].dropna()
        if values.empty:
            continue
        if not any(w in c for w in ('share', 'avg', 'mean', 'rate')):
            lines.append(f'{c}: total over all rows {Value(float(values.sum()))}')
        top = data.loc[values.nlargest(3).index]
        lines.append(f'{c}: highest ' + '; '.join(f'{Value(r[c])} ({label(r)})' for _, r in top.iterrows()))
        low = data.loc[values.idxmin()]
        lines.append(f'{c}: lowest {Value(low[c])} ({label(low)})')
        if time and not any(w in c for w in ('share', 'avg', 'mean', 'rate')):
            groups = [data[time].dt.year.rename('year')] + [data[o] for o in labels if o != time]
            if len(groups) <= 2 and (len(groups) == 1 or data[groups[1].name].nunique() <= 8):
                by_year = data.groupby(groups)[c].sum()
                lines.append(f'{c} by year: ' + '; '.join(
                    f'{" ".join(map(str, k)) if isinstance(k, tuple) else k}: {Value(float(v))}'
                    for k, v in by_year.items()))
    return '\n'.join(lines)


def TextPatterns(sql):
    """Шаблоны поиска по тексту поста в запросе модели (post_text ILIKE '...') -> (шаблоны, через OR ли).
    По ним интерфейс строит дашборд по тем же постам, что посчитал запрос, а Explain пишет «упоминают»."""
    patterns = re.findall(r"post_text\s+I?LIKE\s+'((?:[^']|'')*)'", sql or '', re.IGNORECASE)
    patterns = [p.replace("''", "'") for p in patterns]
    return patterns, bool(patterns) and bool(re.search(r'\bOR\b', sql, re.IGNORECASE))


def Mentions(answer):
    # подсказка для ответа текстом: маленькая модель по одному правилу промпта пишет «провело», а не «упоминают»
    patterns, _ = TextPatterns(answer.sql)
    if not patterns:
        return ''
    words = ', '.join(p.strip('%').replace('%', '…') for p in patterns)
    # в образце нет числа: с числом в образце модель переписывала его в ответ вместо числа из результата
    return (f'\n\nNote: the query counted posts whose text mentions {words}. Never write that it held or organised '
            f'the events. Phrase the answer like this: in Russian «[название] упоминается в [число из результата] '
            f'постах о мероприятиях, связанных с войной в Украине»; in English "[name] is mentioned in [number from '
            f'the result] posts about events related to the war in Ukraine".')


def Total(total):
    if total is None:
        return ''
    return (f'\n\nTotal number of events for the filters of the question (computed separately, also shown below the '
            f'answer): {total}. If the question asks how many events there were and the result has no such total, '
            f'give this one.')


def Explain(answer, lang='ru', model=SQL_MODEL, total=None):
    """Answer с результатом -> (ответ текстом на языке lang, секунды). total — общее число мероприятий по фильтрам
    вопроса, посчитанное кодом (интерфейс: итог дашборда под ответом); нужно, когда в результате только разбивка
    (по форматам и т. п.), а вопрос — «сколько»: иначе модель берёт первое число таблицы."""
    language, numbers, term = LANGUAGES[lang]
    if len(answer.data) <= EXPLAIN_ROWS:
        result = 'Result:\n' + answer.data.to_csv(index=False)
    else:
        result = 'The result is too long to show; facts computed from all its rows:\n' + Facts(answer.data)
    messages = [{'role': 'system', 'content': EXPLAIN.format(language=language, numbers=numbers, term=term)},
                {'role': 'user', 'content': f'Question: {answer.question}\n\nSQL: {answer.sql}\n\n{result}'
                                            f'{Total(total)}{Mentions(answer)}'}]
    reply, stats = llm.Json(messages, EXPLAIN_SCHEMA, num_predict=300, model=model)
    text = str(reply.get('answer', '')).strip()
    print('llm_sql_explain', json.dumps({'question': answer.question, 'lang': lang, 'total': total, **stats}, ensure_ascii=False),
          flush=True)
    return text, stats['seconds']


def ReaderConnect():
    # роль только для чтения APP_DB_*, если она задана (локально: DB_* — основная роль); в Space DB_* — это app_reader
    import psycopg
    user = os.environ.get('APP_DB_USER') or os.environ['DB_USER']
    password = os.environ.get('APP_DB_PASSWORD') if os.environ.get('APP_DB_USER') else os.environ['DB_PASSWORD']
    return psycopg.connect(host=os.environ['DB_HOST'], port=os.environ.get('DB_PORT', '5432'),
                           dbname=os.environ['DB_NAME'], user=user, password=password,
                           sslmode=os.environ.get('DB_SSLMODE', 'prefer'), connect_timeout=15, autocommit=True)


def Ready():
    return llm.Ready(SQL_MODEL)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('questions', nargs='*')
    parser.add_argument('--selftest', action='store_true', help='вопросы из SELFTEST')
    parser.add_argument('--region', help='регион из базы, как его передаёт роутер')
    args = parser.parse_args()
    questions = [(q, args.region) for q in args.questions] + \
        [q if isinstance(q, tuple) else (q, None) for q in (SELFTEST if args.selftest else [])]
    with ReaderConnect() as conn:
        for question, region in questions:
            answer = Solve(question, conn, region=region)
            print(f'\n{question}  [регион: {region}]  ({answer.seconds} с, попыток {len(answer.attempts)})\n'
                  f'{answer.title}\n{answer.sql}')
            if answer.error:
                print('ОШИБКА:', answer.error)
            else:
                print(answer.data.head(15).to_string(index=False), flush=True)
                # общее число для ответа текстом — как итог дашборда в интерфейсе (здесь — только по поиску по тексту)
                patterns, any_ = TextPatterns(answer.sql)
                total = None
                if patterns:
                    op = 'ANY' if any_ else 'ALL'
                    total = conn.execute(f'SELECT count(*) FROM dash.events WHERE post_text ILIKE {op}(%s)',
                                         [patterns]).fetchone()[0]
                text, seconds = Explain(answer, total=total)
                print(f'{text}  ({seconds} с)', flush=True)
