"""Роутер инструмента: языковая модель решает, как отвечать на вопрос, и достаёт из него фильтры.

Пути: count — количественный вопрос, ответ считается SQL-запросом (эксперимент 1, sql/llm_sql.py); posts —
качественный вопрос, ответ по найденным постам (эксперимент 2, text_search/retrieve.py + answer.py); both — вопрос
и о числах, и о том, что и как делали («сколько … и какие …»): оба ответа сразу; photos — пользователь хочет увидеть
фото (эксперимент 3, photo_search/search/search.py).
Фильтры (период, регион или группа регионов, типы учреждений) применяются в поиске постов и фото; в количественном вопросе их учитывает
сам SQL, а интерфейс строит по ним дашборд под ответом. Форматы (formats) берутся только для дашборда: в поиске постов
и фото фильтр по формату отбросил бы нужные посты (классификатор форматов ошибается, точное совпадение 72%). Регион модели сводится к названию из базы (Region): модель пишет «Татарстан», в базе «Республика Татарстан».
Группу регионов (регионы на границе с Украиной, федеральные округа) код находит в самом вопросе (Group) и заменяет
списком регионов (GROUPS): роутер возвращает один регион, и «приграничные регионы» терялись.

    python rag_tool/router.py "Как школы собирали посылки на фронт в 2024 году?"   # нужны Ollama и база
    python rag_tool/router.py --selftest                                         # вопросы SELFTEST
"""
import difflib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402

ROUTES = ['count', 'posts', 'both', 'photos']
TYPES = ['школа', 'детсад', 'школа_детсад', 'объединение при школе', 'объединение при детсаде', 'колледж', 'вуз']

SYSTEM = """You route questions to a research tool about war-related activities (the war in Ukraine) in Russian \
schools, kindergartens, colleges and universities, based on 987k VK posts of these institutions, January 2022 – \
June 2026. Answer with JSON.

route — how to answer:
- "count": the answer is computed: a number, a ranking, a share, a comparison or a change over time (how many, \
how often, which regions most, what share, by month or year, more or less than).
- "posts": the answer must be read from post texts: what institutions did and how, examples, descriptions, what \
was said or written, who took part, reasons, wording, typical events.
- "both": the question asks for numbers AND for what was done or how ("сколько … и что / как / какие …", "how many … \
and what kind of …"). Asking how many events there were and of which formats or kinds is "both".
- "photos": the user wants to see pictures: show photos, what something looks like, images of a scene or object.

Filters, only if the question states them, otherwise empty:
- date_from, date_to: YYYY-MM-DD ("в 2024 году" → 2024-01-01 and 2024-12-31; "весной 2023" → 2023-03-01 and \
2023-05-31; "after 2025" → date_from 2025-01-01)
- region: one Russian federal subject in its official Russian name ("в Татарстане" → "Республика Татарстан", \
"в Москве" → "город Москва", "Подмосковье" → "Московская область", "Kuban" → "Краснодарский край"); a city → its \
region ("в Казани" → "Республика Татарстан")
- institution_types: any of "школа" (schools, pupils), "детсад" (kindergartens), "колледж" (colleges), "вуз" \
(universities, students of universities); "учебные заведения" or no type → []
- formats: event formats the question is about: 1 gifts for soldiers (letters, parcels, cards), 2 camouflage nets, \
trench candles and other handmade items for the army, 3 humanitarian aid collections, 4 meetings with war \
participants (участники СВО, veterans), 5 museums and exhibitions, 6 concerts, 7 lessons and class hours (уроки \
мужества, Разговоры о важном), 8 other; war-related activities in general → []

Examples:
"Сколько событий провели детские сады в 2023 году?" → {"route": "count", "date_from": "2023-01-01", "date_to": \
"2023-12-31", "region": "", "institution_types": ["детсад"], "formats": []}
"Какие регионы чаще всего плели маскировочные сети?" → {"route": "count", "date_from": "", "date_to": "", \
"region": "", "institution_types": [], "formats": [2]}
"Как школы Татарстана собирали посылки на фронт?" → {"route": "posts", "date_from": "", "date_to": "", \
"region": "Республика Татарстан", "institution_types": ["школа"], "formats": [1]}
"What do children write in letters to soldiers?" → {"route": "posts", "date_from": "", "date_to": "", "region": "", \
"institution_types": [], "formats": [1]}
"Зачем в колледжи приглашают участников СВО?" → {"route": "posts", "date_from": "", "date_to": "", "region": "", \
"institution_types": ["колледж"], "formats": [4]}
"Покажи фото, где дети плетут маскировочные сети" → {"route": "photos", "date_from": "", "date_to": "", \
"region": "", "institution_types": [], "formats": [2]}
"Как выглядит Парта героя в Подмосковье?" → {"route": "photos", "date_from": "", "date_to": "", \
"region": "Московская область", "institution_types": [], "formats": []}
"Сколько школ Татарстана собирали посылки на фронт и что в них клали?" → {"route": "both", "date_from": "", \
"date_to": "", "region": "Республика Татарстан", "institution_types": ["школа"], "formats": [1]}
"Has the share of war-related posts of universities grown since 2024?" → {"route": "count", "date_from": \
"2024-01-01", "date_to": "", "region": "", "institution_types": ["вуз"], "formats": []}"""

SCHEMA = {'type': 'object', 'properties': {
    'route': {'type': 'string', 'enum': ROUTES},
    'date_from': {'type': 'string'}, 'date_to': {'type': 'string'}, 'region': {'type': 'string'},
    'institution_types': {'type': 'array', 'items': {'type': 'string', 'enum': TYPES}},
    'formats': {'type': 'array', 'items': {'type': 'integer', 'enum': list(range(1, 9))}}},
    'required': ['route', 'date_from', 'date_to', 'region', 'institution_types', 'formats']}


# группы регионов: названия из базы. Граница с Украиной — по сухопутной границе России до 2014 г. (Крым — сам
# аннексированная часть Украины, в группу не входит); федеральные округа — по делению России (Крым и Севастополь
# Россия относит к Южному округу)
GROUPS = {
    'border_ukraine': ['Белгородская область', 'Брянская область', 'Воронежская область', 'Курская область',
                       'Ростовская область'],
    'cfd': ['Белгородская область', 'Брянская область', 'Владимирская область', 'Воронежская область',
            'Ивановская область', 'Калужская область', 'Костромская область', 'Курская область', 'Липецкая область',
            'Московская область', 'Орловская область', 'Рязанская область', 'Смоленская область',
            'Тамбовская область', 'Тверская область', 'Тульская область', 'Ярославская область', 'город Москва'],
    'nwfd': ['Республика Карелия', 'Республика Коми', 'Архангельская область', 'Ненецкий автономный округ',
             'Вологодская область', 'Калининградская область', 'Ленинградская область', 'Мурманская область',
             'Новгородская область', 'Псковская область', 'город Санкт-Петербург'],
    'sfd': ['Республика Адыгея', 'Республика Калмыкия', 'Республика Крым', 'Краснодарский край',
            'Астраханская область', 'Волгоградская область', 'Ростовская область', 'город Севастополь'],
    'ncfd': ['Республика Дагестан', 'Республика Ингушетия', 'Кабардино-Балкарская Республика',
             'Карачаево-Черкесская Республика', 'Республика Северная Осетия - Алания', 'Чеченская Республика',
             'Ставропольский край'],
    'vfd': ['Республика Башкортостан', 'Республика Марий Эл', 'Республика Мордовия', 'Республика Татарстан',
            'Удмуртская Республика', 'Чувашская Республика', 'Пермский край', 'Кировская область',
            'Нижегородская область', 'Оренбургская область', 'Пензенская область', 'Самарская область',
            'Саратовская область', 'Ульяновская область'],
    'ufd': ['Курганская область', 'Свердловская область', 'Тюменская область', 'Челябинская область',
            'Ханты-Мансийский автономный округ - Югра', 'Ямало-Ненецкий автономный округ'],
    'sibfd': ['Республика Алтай', 'Республика Тыва', 'Республика Хакасия', 'Алтайский край', 'Красноярский край',
              'Иркутская область', 'Кемеровская область', 'Новосибирская область', 'Омская область',
              'Томская область'],
    'fefd': ['Республика Бурятия', 'Республика Саха (Якутия)', 'Забайкальский край', 'Камчатский край',
             'Приморский край', 'Хабаровский край', 'Амурская область', 'Магаданская область',
             'Сахалинская область', 'Еврейская автономная область', 'Чукотский автономный округ'],
}
# как группу называют в вопросе (по-русски и по-английски); \b — граница слова: «Новосибирская» не «Сибирь»
GROUP_PATTERNS = {
    'border_ukraine': r'пригранич|границ\w*\s+с\s+украин|border\w*\s+(with\s+)?ukrain|ukrain\w*\s+border',
    'cfd': r'\bцфо\b|центральн\w*\s+(федеральн|округ)|central\s+federal',
    'nwfd': r'\bсзфо\b|северо-западн\w*\s+(федеральн|округ)|north[- ]?western\s+federal',
    'sfd': r'\bюфо\b|южн\w*\s+(федеральн|округ)|southern\s+federal',
    'ncfd': r'\bскфо\b|северо-кавказск|северн\w*\s+кавказ|north\s+caucas',
    'vfd': r'\bпфо\b|приволжск|поволжь|volga',
    'ufd': r'\bуфо\b|уральск\w*\s+(федеральн|округ)|\bна\s+урале|\burals?\b',
    'sibfd': r'\bсфо\b|\bсибир|\bsiberia',
    'fefd': r'\bдфо\b|дальн\w*\s+восто|дальневосточн|far\s+east',
}


def Group(text):
    # группа регионов в тексте вопроса или в регионе модели -> её ключ в GROUPS или ''
    text = (text or '').lower()
    return next((k for k, p in GROUP_PATTERNS.items() if re.search(p, text)), '')


@dataclass
class Route:
    route: str
    date_from: str | None = None
    date_to: str | None = None
    region: str | None = None        # название из базы; None — не указан, не найден или указана группа
    region_asked: str = ''           # как его написала модель
    region_group: str = ''           # группа регионов (ключ GROUPS), если вопрос о ней
    regions: list = field(default_factory=list)  # регионы фильтра: [region] или регионы группы
    institution_types: list = field(default_factory=list)
    formats: list = field(default_factory=list)  # форматы 1–8 (только для дашборда)
    seconds: float = 0.0


def Date(value):
    return value if re.fullmatch(r'20\d\d-\d\d-\d\d', value or '') else None


# разговорные названия, которых не найти по корню слова
ALIASES = {'чечня': 'Чеченская Республика', 'кубань': 'Краснодарский край', 'подмосковье': 'Московская область',
           'хмао': 'Ханты-Мансийский автономный округ - Югра', 'янао': 'Ямало-Ненецкий автономный округ',
           'ямал': 'Ямало-Ненецкий автономный округ', 'кузбасс': 'Кемеровская область', 'москва': 'город Москва',
           'питер': 'город Санкт-Петербург', 'спб': 'город Санкт-Петербург', 'мо': 'Московская область',
           'севастополь': 'город Севастополь'}


def Region(asked, regions):
    # регион модели -> название из базы: точное совпадение без регистра, иначе ближайшее по написанию
    # среди регионов с общим корнем слова (первые 4 буквы); нет такого — None
    if not asked:
        return None
    lower = {r.lower(): r for r in regions}
    key = asked.lower().strip(' .')
    if key in lower:
        return lower[key]
    if ALIASES.get(key) in regions:
        return ALIASES[key]
    stems = {w[:4] for w in re.findall(r'\w{4,}', asked.lower())} - {'обла', 'респ', 'горо', 'край', 'авто', 'окру'}
    candidates = [r for r in regions if stems & {w[:4] for w in re.findall(r'\w{4,}', r.lower())}]
    if not candidates:
        return None
    return max(candidates, key=lambda r: difflib.SequenceMatcher(None, asked.lower(), r.lower()).ratio())


def Ask(question, regions):
    """Вопрос -> Route. regions — названия регионов в базе (для Region)."""
    reply, stats = llm.Json([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': question}],
                            SCHEMA, num_predict=200)
    route = reply.get('route') if reply.get('route') in ROUTES else 'posts'
    asked = str(reply.get('region') or '').strip()
    print('router', {'route': route, 'region': asked, 'formats': reply.get('formats'), 'seconds': stats['seconds'],
                     'prompt_tokens': stats['prompt_tokens'], 'prompt_seconds': stats['prompt_seconds']}, flush=True)
    group = Group(question) or Group(asked)
    region = None if group else Region(asked, regions)
    members = [r for r in GROUPS[group] if r in regions] if group else ([region] if region else [])
    return Route(route=route, date_from=Date(reply.get('date_from')), date_to=Date(reply.get('date_to')),
                 region=region, region_asked=asked, region_group=group, regions=members,
                 institution_types=[t for t in reply.get('institution_types') or [] if t in TYPES],
                 formats=sorted({int(f) for f in reply.get('formats') or [] if str(f).isdigit() and 1 <= int(f) <= 8}),
                 seconds=stats['seconds'])


# проверка роутера (в Space: TOOL_SELFTEST=1); вопросов нет среди примеров промпта
SELFTEST = ['Сколько колледжей Свердловской области писали о сборе гуманитарной помощи?',
            'Как изменилась доля постов о войне у детских садов с 2022 по 2025 год?',
            'Какие мероприятия проводят школы ко Дню героев Отечества?',
            'Кого приглашают на уроки мужества в Кузбассе?',
            'Покажи фотографии Бессмертного полка в детском саду',
            'Фото юнармейцев в Москве весной 2024',
            'In which month of 2023 were there the most events?',
            'How do universities describe meetings with soldiers?',
            'Как выглядят окопные свечи, которые делают школьники?',
            'Что пишут вузы о мобилизованных студентах?',
            'сколько встреч с участниками сво прошло в детсадах татарстана в 2024-2026?',
            'сколько мероприятий провело Движение первых и каких форматов были эти мероприятия',
            'сколько мероприятий провела юнармия в школах на приграничных с украиной регионах?']

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'database'))
    from db import Connect
    with Connect() as conn:
        known = [r for (r,) in conn.execute('SELECT DISTINCT region FROM event_publics WHERE region IS NOT NULL')]
    for q in [a for a in sys.argv[1:] if a != '--selftest'] or SELFTEST:
        print(q, '→', Ask(q, known), flush=True)
