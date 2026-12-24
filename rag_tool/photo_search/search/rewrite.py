"""Подход B: языковая модель переписывает запрос в короткие описания того, что видно на фото, — по-русски и
по-английски, на каком бы языке ни был запрос. Векторы описаний (MetaCLIP 2, text_encoder.py) усредняются в один
вектор запроса (search.py, QueryVector).

Модель — та же, что у всего инструмента (rag_tool/llm.py): с ключом LLM_API_KEY — через API (Qwen3-235B-A22B,
с 2026-12-24), без ключа — в Ollama (родной API /api/chat: он умеет отключать рассуждения, задавать число потоков и
отдаёт число токенов и время; результаты эксперимента 3 до 2026-12-24 посчитаны с qwen3-vl:4b в Ollama). Переменные окружения: LLM_URL (по умолчанию http://localhost:11434), LLM_MODEL
(qwen3-vl:4b-instruct), LLM_THREADS (число потоков; по умолчанию Ollama берёт число физических ядер).
У моделей с рассуждениями (qwen3) они отключаются: с ними ответ в десятки раз медленнее.
В HF Space Ollama работает в том же контейнере (rag_tool/app/space/). Сравнение моделей по скорости —
rewrite_benchmark.py.

    python rag_tool/photo_search/search/rewrite.py "окопные свечи"
    python rag_tool/photo_search/search/rewrite.py --sanity     # все запросы queries/sanity_queries.csv + время
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # rag_tool: llm.py
import llm  # noqa: E402

# адрес без /v1: раньше здесь был OpenAI-совместимый API, старое значение переменной тоже подходит
LLM_URL = re.sub(r'/v1/?$', '', os.environ.get('LLM_URL', 'http://localhost:11434').rstrip('/'))
LLM_MODEL = os.environ.get('LLM_MODEL', 'qwen3-vl:4b-instruct')
LLM_THREADS = int(os.environ['LLM_THREADS']) if os.environ.get('LLM_THREADS') else None
N_PER_LANG = 3
SANITY = Path(__file__).resolve().parents[1] / 'queries' / 'sanity_queries.csv'

# местные символы и практики, которых CLIP может не знать: модель переводит их во внешний вид. В промпт попадают
# только пункты, слова которых есть в запросе: если дать весь словарь, 4B-модель переносит красные береты, портреты
# на палках и «Парту героя» в запросы, где о них ничего нет. Ключи в нижнем регистре, рус. и англ.: обычный ключ —
# начало слова или фразы, ключ с «=» — слово целиком (иначе «сво» находилось бы в «сводный хор»).
GLOSSARY = [
    (('георгиевск', 'st. george', 'st george', 'saint george'),
     'георгиевская лента → лента в оранжево-чёрную полоску / St. George ribbon, a ribbon with orange and black '
     'stripes (never "Georgian ribbon")'),
    (('парта героя', 'парты героя', 'парту героя', 'партой героя', "hero's desk", 'hero desk'),
     '«Парта героя» → школьная парта с портретом в рамке и табличкой погибшего солдата / a school desk with a framed '
     'portrait and a plaque of a fallen soldier'),
    (('буква z', 'буквы z', 'букву z', 'буква v', 'буквы v', 'букву v', 'letter z', 'letter v', '=z', '=v'),
     'буква Z, буква V → большие латинские буквы Z или V, часто оранжево-чёрные, из бумаги, шаров или из детей, '
     'вставших этой фигурой / large Latin letters Z or V, often orange-black, made of paper, balloons or children '
     'standing in that shape'),
    (('юнарм', 'yunarm', 'young army'),
     'Юнармия, юнармейцы → дети и подростки в красных беретах и форме / children and teenagers in red berets and '
     'military-style uniform'),
    (('окопн', 'trench candle'),
     'окопные свечи → жестяные банки, набитые свёрнутым картоном и залитые воском / tin cans filled with rolled '
     'cardboard and wax'),
    (('маскир', 'маскс', 'camouflage', 'camo net'),
     'маскировочные сети → большие сети, переплетённые зелёными и коричневыми полосками ткани / large nets woven with '
     'green and brown strips of fabric'),
    (('=сво', '=svo', 'special military operation', 'спецоперац'),
     'СВО, участник СВО → война на Украине; военный в форме, часто с медалями / the war in Ukraine (never "SVO"); '
     'a soldier in military uniform, often with medals'),
    (('бессмертн', 'immortal regiment'),
     'Бессмертный полк → шествие людей с портретами солдат на палках / a march of people carrying portraits of '
     'soldiers on sticks'),
]


def Glossary(query):
    # пункты словаря, слова которых есть в запросе
    text = query.lower()

    def Found(key):
        if key.startswith('='):
            return re.search(rf'(?<!\w){re.escape(key[1:])}(?!\w)', text) is not None
        return re.search(rf'(?<!\w){re.escape(key)}', text) is not None

    return [line for keys, line in GLOSSARY if any(Found(k) for k in keys)]


def System(n):
    return f"""You help search photos from VK posts of Russian schools, kindergartens and colleges about \
military-patriotic events. The search engine compares a text with photos (CLIP), so it works best with short, \
concrete descriptions of what is visible in a photo: people, their age, actions, objects, colors, place.

Rewrite the user's query into {n} descriptions in Russian and {n} in English, whatever the \
language of the query. Rules:
- Each description is one photo caption. Its length follows the query: a short query gives short captions, a long query keeps all its details.
- Keep everything the query asks for and add nothing else: at most a general setting \
(school, classroom, kindergarten, children). Do not invent specific details the query does not mention: \
number, gender or clothes of people, furniture, exact place, background, poses.
- Do not copy the query: every description says what is visible in the photo. The descriptions in each \
language must differ from each other: other wording, the object alone, people with the object, the typical \
way it looks in a photo. Never repeat a description.
- Do not add people, uniforms, berets, flags, symbols or events the query does not mention.
- Describe what is seen, not abstract ideas or opinions.
- Russian descriptions must be natural, grammatical Russian, not a word-by-word translation.
- English descriptions must be fully in English: translate every Russian term (e.g. Бессмертный полк → Immortal Regiment march), never leave Cyrillic.

Answer with JSON only: {{"ru": [...], "en": [...]}}"""

EXAMPLE = ('дети плетут маскировочные сети',
           {'ru': ['дети плетут сеть из зелёных и коричневых полосок ткани',
                   'большая маскировочная сеть, переплетённая полосками ткани',
                   'школьники держат готовую маскировочную сеть'],
            'en': ['children weaving a net from green and brown fabric strips',
                   'a large camouflage net woven with fabric strips',
                   'schoolchildren holding a finished camouflage net']})

SCHEMA = {'type': 'object', 'required': ['ru', 'en'],
          'properties': {lang: {'type': 'array', 'items': {'type': 'string'}} for lang in ('ru', 'en')}}


def UserMessage(query):
    # запрос и, если в нём есть местные термины, их внешний вид
    terms = Glossary(query)
    if not terms:
        return query
    return (f'{query}\n\nLocal terms in this query, describe their appearance. Names that are often written on the '
            f'objects themselves (Парта героя, Бессмертный полк, Юнармия, СВО) must not appear in the descriptions: '
            f'the search would find photos with this inscription instead of photos of the thing.\n'
            + '\n'.join(f'- {t}' for t in terms))


@lru_cache(maxsize=None)
def Thinks(model):
    # модель умеет рассуждать (qwen3): тогда рассуждения отключаются параметром think
    r = requests.post(f'{LLM_URL}/api/show', json={'model': model}, timeout=30)
    r.raise_for_status()
    return 'thinking' in r.json().get('capabilities', [])


def Ask(query, model=LLM_MODEL, n=N_PER_LANG, schema=True, threads=LLM_THREADS):
    """Один запрос к модели без кэша: ({'ru': [...], 'en': [...]}, статистика). schema=False — просто JSON без
    схемы (без грамматики на каждом токене); threads — число потоков Ollama (None — как решит Ollama)."""
    example = {lang: texts[:n] for lang, texts in EXAMPLE[1].items()}
    messages = [{'role': 'system', 'content': System(n)},
                {'role': 'user', 'content': UserMessage(EXAMPLE[0])},
                {'role': 'assistant', 'content': json.dumps(example, ensure_ascii=False)},
                {'role': 'user', 'content': UserMessage(query)}]
    if llm.REMOTE and model == LLM_MODEL:  # через API: модель инструмента (llm.LLM_MODEL); замер Ollama (rewrite_benchmark) — локально
        answer, api = llm.Json(messages, SCHEMA, num_predict=1000)
        return Clean(answer, n), {'model': llm.LLM_MODEL, **api}
    options = {'temperature': 0, 'seed': 0, 'num_predict': 1000}
    if threads:
        options['num_thread'] = threads
    body = {'model': model, 'messages': messages, 'stream': False, 'keep_alive': -1, 'options': options,
            'format': SCHEMA if schema else 'json'}
    if Thinks(model):
        body['think'] = False
    start = time.time()
    r = requests.post(f'{LLM_URL}/api/chat', json=body, timeout=600)
    r.raise_for_status()
    data = r.json()
    result = Clean(json.loads(data['message']['content']), n)
    ns = 1e9  # Ollama отдаёт длительности в наносекундах
    stats = {'model': model, 'seconds': round(time.time() - start, 1),
             'load': round(data.get('load_duration', 0) / ns, 1),
             'prompt_tokens': data.get('prompt_eval_count', 0),
             'prompt_seconds': round(data.get('prompt_eval_duration', 0) / ns, 1),
             'output_tokens': data.get('eval_count', 0),
             'output_seconds': round(data.get('eval_duration', 0) / ns, 1)}
    return result, stats


def Clean(answer, n=N_PER_LANG):
    # повторы убираются: маленькая модель иногда пишет одно описание трижды, а одинаковые векторы ничего не дают
    result = {lang: list(dict.fromkeys(s.strip() for s in answer.get(lang, []) if isinstance(s, str) and s.strip()))[:n]
              for lang in ('ru', 'en')}
    if not result['ru'] and not result['en']:
        raise ValueError(f'Модель не дала описаний: {answer}')
    return result


@lru_cache(maxsize=512)
def Rewrite(query):
    """Запрос -> {'ru': [...], 'en': [...]}. Детерминированно (temperature 0), повторный запрос — из кэша.
    Время и число токенов — в лог: по ним видно, на что ушло время."""
    result, stats = Ask(query)
    print('rewrite', json.dumps({'query': query, **stats}, ensure_ascii=False), flush=True)
    return result


def Texts(rewrites):
    return rewrites['ru'] + rewrites['en']


def Ready():
    # API: ключ действует; Ollama: поднята и модель на месте
    if llm.REMOTE:
        return llm.Ready()
    try:
        r = requests.get(f'{LLM_URL}/api/tags', timeout=5)
        return r.ok and any(m['name'] == LLM_MODEL for m in r.json().get('models', []))
    except requests.RequestException:
        return False


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('queries', nargs='*')
    parser.add_argument('--sanity', action='store_true', help='запросы из queries/sanity_queries.csv')
    args = parser.parse_args()
    queries = args.queries
    if args.sanity:
        with open(SANITY, encoding='utf-8') as f:
            queries += [row['query'] for row in csv.DictReader(f)]
    for query in queries:
        start = time.time()
        rewrites = Rewrite(query)
        print(f'\n{query}  ({time.time() - start:.1f} с)', flush=True)
        for text in Texts(rewrites):
            print('  -', text, flush=True)
