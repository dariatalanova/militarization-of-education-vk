"""Русская и английская версии интерфейса: подписи, форматы, типы учреждений, регионы.

Значения в базе (тип учреждения, регион) остаются русскими: в фильтрах выбираются они, переводится только
подпись. Тексты постов и названия пабликов не переводятся.
"""
import streamlit as st

LANGS = {'ru': 'RU', 'en': 'EN'}

TEXTS = {
    'annexed': {'ru': 'аннексирован', 'en': 'annexed'},
    # поиск
    'loading_model': {'ru': 'Загружается модель для запросов (один раз после запуска)…',
                      'en': 'Loading the query model (once after start)…'},
    'rewriting': {'ru': 'Модель переписывает запрос…', 'en': 'The model is rewriting the query…'},
    'llm_unavailable': {'ru': 'Модель для переписывания запроса недоступна, поиск выполнен по запросу как есть.',
                        'en': 'The query-rewriting model is unavailable; the query was searched as is.'},
    'rewrites_title': {'ru': 'Как модель переписала запрос', 'en': 'How the model rewrote the query'},
    'searching': {'ru': 'Ищу…', 'en': 'Searching…'},
    'blurring': {'ru': 'Размываю лица на фото…', 'en': 'Blurring faces in the photos…'},
    'photo_unavailable': {'ru': 'Фото не показано: не удалось загрузить его и проверить лица.',
                          'en': 'Photo hidden: it could not be loaded and checked for faces.'},
    'show_more': {'ru': 'Показать ещё', 'en': 'Show more'},
    'shown_of': {'ru': 'Показано {shown} из {total}', 'en': 'Showing {shown} of {total}'},
    'nothing_found': {'ru': 'Похожих фото не найдено: попробуйте переформулировать запрос или ослабить фильтры.',
                      'en': 'No matching photos: try rephrasing the query or loosening the filters.'},
    'no_region': {'ru': 'регион не указан', 'en': 'region unknown'},
    'formats_label': {'ru': 'Формат', 'en': 'Format'},
    'similarity': {'ru': 'Сходство', 'en': 'Similarity'},
    'post_text': {'ru': 'Текст поста', 'en': 'Post text (Russian)'},
    # инструмент: вопрос и роутер (tool_view.py)
    'app_title': {'ru': 'Школы и война', 'en': 'Schools and the war'},
    'question': {'ru': 'Вопрос', 'en': 'Question'},
    'question_placeholder': {'ru': 'Спросите о числах, о том, что и как делали, или попросите показать фото',
                             'en': 'Ask about numbers, about what was done and how, or ask to see photos'},
    'ask_button': {'ru': 'Спросить', 'en': 'Ask'},
    'examples': {'ru': 'Примеры', 'en': 'Examples'},
    'routing': {'ru': 'Определяю тип вопроса…', 'en': 'Working out the type of question…'},
    'router_unavailable': {'ru': 'языковая модель недоступна (она работает только в онлайн-версии): показан поиск '
                                 'по фото',
                           'en': 'the language model is unavailable (it runs only in the online version): showing '
                                 'the photo search'},
    'filters_from_question': {'ru': 'фильтры из вопроса: {filters}', 'en': 'filters from the question: {filters}'},
    'region_not_found': {'ru': '«{region}» (регион не распознан, не учитывается)',
                         'en': '"{region}" (region not recognised, ignored)'},
    'overview_title': {'ru': 'Обзор данных', 'en': 'Data overview'},
    'dashboard_for_question': {'ru': 'Данные по вопросу', 'en': 'Data for the question'},
    'mentions': {'ru': 'посты, где упоминается {words}', 'en': 'posts mentioning {words}'},
    'or': {'ru': 'или', 'en': 'or'},
    # группы регионов (router.GROUPS); n — сколько регионов
    'group_border_ukraine': {'ru': 'регионы на границе с Украиной ({n})', 'en': 'regions bordering Ukraine ({n})'},
    'group_cfd': {'ru': 'Центральный федеральный округ', 'en': 'Central Federal District'},
    'group_nwfd': {'ru': 'Северо-Западный федеральный округ', 'en': 'Northwestern Federal District'},
    'group_sfd': {'ru': 'Южный федеральный округ', 'en': 'Southern Federal District'},
    'group_ncfd': {'ru': 'Северо-Кавказский федеральный округ', 'en': 'North Caucasian Federal District'},
    'group_vfd': {'ru': 'Приволжский федеральный округ', 'en': 'Volga Federal District'},
    'group_ufd': {'ru': 'Уральский федеральный округ', 'en': 'Ural Federal District'},
    'group_sibfd': {'ru': 'Сибирский федеральный округ', 'en': 'Siberian Federal District'},
    'group_fefd': {'ru': 'Дальневосточный федеральный округ', 'en': 'Far Eastern Federal District'},
    'no_filters': {'ru': 'в вопросе нет фильтров: все данные', 'en': 'the question has no filters: all data'},
    # количественный вопрос (эксперимент 1: rag_tool/sql/templates.py, запасной вариант — llm_sql.py)
    'ask_thinking': {'ru': 'Модель выбирает запрос и база считает (~{sec} с)…',
                     'en': 'The model is choosing a query and the database is counting (~{sec} s)…'},
    'ask_template': {'ru': 'Запрос по шаблону «{name}»: модель выбрала шаблон и его параметры, SQL собран кодом.',
                     'en': 'Query from the template "{name}": the model chose the template and its parameters, the '
                           'SQL was built by code.'},
    'ask_llm_sql': {'ru': 'Ни один шаблон не подошёл: SQL-запрос написала модель, проверьте его.',
                    'en': 'No template fitted: the SQL query was written by the model, check it.'},
    'ask_unavailable': {'ru': 'Языковая модель недоступна (она работает только в онлайн-версии), поэтому '
                              'числовые вопросы здесь не работают.',
                        'en': 'The language model is unavailable (it runs only in the online version), so questions '
                              'about numbers do not work here.'},
    'ask_explaining': {'ru': 'Модель пишет ответ по результату (~{sec} с)…',
                       'en': 'The model is writing an answer from the result (~{sec} s)…'},
    # качественный вопрос (эксперимент 2, posts_view.py)
    'loading_text_model': {'ru': 'Загружается модель для поиска по текстам (один раз после запуска)…',
                           'en': 'Loading the text search model (once after start)…'},
    'searching_posts': {'ru': 'Ищу посты…', 'en': 'Searching posts…'},
    'no_posts': {'ru': 'Подходящих постов не найдено.', 'en': 'No matching posts found.'},
    'posts_title': {'ru': 'Найденные посты', 'en': 'Posts found'},
    'answering': {'ru': 'Модель читает посты и пишет ответ (~{sec} с)…',
                  'en': 'The model is reading the posts and writing an answer (~{sec} s)…'},
    'answer_unavailable': {'ru': 'Языковая модель недоступна (она работает только в онлайн-версии): ниже только '
                                 'найденные посты.',
                           'en': 'The language model is unavailable (it runs only in the online version): only the '
                                 'posts found are shown below.'},
    'answer_note': {'ru': 'Ответ написала языковая модель по {n} постам ниже (по началу каждого); номера в скобках — '
                          'номера постов. Модель может ошибаться: проверьте по постам.',
                    'en': 'Written by a language model from the {n} posts below (the beginning of each); numbers in '
                          'brackets are post numbers. The model can make mistakes: check against the posts.'},
    'cited': {'ru': 'есть в ответе', 'en': 'cited'},
    'full_text': {'ru': 'Показать весь текст', 'en': 'Show the full text'},
    'ask_sql': {'ru': 'SQL-запрос', 'en': 'SQL query'},
    'ask_table': {'ru': 'Таблица', 'en': 'Table'},
    'ask_failed': {'ru': 'Не получилось ответить: запрос модели не выполнился ({error}).',
                   'en': 'Could not answer: the query written by the model failed ({error}).'},
    'ask_refused': {'ru': 'Модель решила, что на этот вопрос по данным ответить нельзя: {why}',
                    'en': 'The model decided that the data cannot answer this question: {why}'},
    'ask_empty': {'ru': 'Запрос выполнился, но ничего не нашёл.', 'en': 'The query ran but found nothing.'},
    'ask_truncated': {'ru': 'Показаны первые {n} строк.', 'en': 'The first {n} rows are shown.'},
    # дашборд
    'counting': {'ru': 'Считаю…', 'en': 'Calculating…'},
    'events': {'ru': 'Мероприятия о войне в Украине', 'en': 'Events about the war in Ukraine'},
    'events_axis': {'ru': 'мероприятия', 'en': 'events'},
    'publics': {'ru': 'Паблики учреждений', 'en': 'Institution publics'},
    'regions': {'ru': 'Регионы', 'en': 'Regions'},
    'no_events': {'ru': 'Мероприятий нет.', 'en': 'No events.'},
    'events_by_day': {'ru': 'Мероприятия о войне в Украине по дням', 'en': 'Events about the war in Ukraine per day'},
    'share_title': {'ru': 'Доля мероприятий о войне в Украине среди всех постов',
                    'en': 'Share of events about the war in Ukraine among all posts'},
    'formats_title': {'ru': 'Форматы мероприятий', 'en': 'Event formats'},
    'types_title': {'ru': 'Типы учреждений', 'en': 'Institution types'},
    'regions_title': {'ru': 'Мероприятия на 10 тыс. несовершеннолетних по регионам',
                      'en': 'Events per 10,000 minors by region'},
    'per_minors': {'ru': 'на 10 тыс. несовершеннолетних', 'en': 'per 10,000 minors'},
}

# примеры вопросов: количественный, качественный, по фото (не из тестовых наборов экспериментов)
EXAMPLES = {
    'ru': ['Как менялось число встреч с участниками СВО по месяцам?', 'Как детские сады собирают гуманитарную помощь?',
           'Покажи, как дети плетут маскировочные сети'],
    'en': ['How did meetings with war veterans change by month?', 'How do kindergartens collect humanitarian aid?',
           'Show children weaving camouflage nets'],
}

# названия столбцов, которые пишет модель в SQL (правила в rag_tool/sql/llm_sql.py), — подписи графиков и таблиц
COLUMNS = {
    'events': {'ru': 'Мероприятия', 'en': 'Events'}, 'publics': {'ru': 'Учреждения', 'en': 'Institutions'},
    'share': {'ru': 'Доля', 'en': 'Share'}, 'month': {'ru': 'Месяц', 'en': 'Month'}, 'year': {'ru': 'Год', 'en': 'Year'},
    'region': {'ru': 'Регион', 'en': 'Region'}, 'institution_type': {'ru': 'Тип учреждения', 'en': 'Institution type'},
    'format': {'ru': 'Формат', 'en': 'Format'}, 'posts': {'ru': 'Посты', 'en': 'Posts'},
    'n_posts': {'ru': 'Все посты', 'en': 'All posts'}, 'n_events': {'ru': 'Мероприятия', 'en': 'Events'},
    'city_name': {'ru': 'Город', 'en': 'City'}, 'public_name': {'ru': 'Паблик', 'en': 'Public'},
    'avg_events': {'ru': 'Мероприятий в среднем', 'en': 'Average events'},
    'per_10k_minors': {'ru': 'На 10 тыс. несовершеннолетних', 'en': 'Per 10,000 minors'},
    'day': {'ru': 'День', 'en': 'Day'},
}

# шаблоны запросов (rag_tool/sql/templates.py, подход 2 эксперимента 1)
TEMPLATE_NAMES = {
    'total': {'ru': 'итог', 'en': 'total'}, 'by_time': {'ru': 'по времени', 'en': 'over time'},
    'share': {'ru': 'доля среди всех постов', 'en': 'share of all posts'},
    'by_region': {'ru': 'по регионам', 'en': 'by region'}, 'by_city': {'ru': 'по городам', 'en': 'by city'},
    'by_type': {'ru': 'по типам учреждений', 'en': 'by institution type'},
    'by_type_time': {'ru': 'типы учреждений по времени', 'en': 'institution types over time'},
    'by_format': {'ru': 'по форматам', 'en': 'by format'},
    'by_format_time': {'ru': 'форматы по времени', 'en': 'formats over time'},
    'top_publics': {'ru': 'учреждения', 'en': 'institutions'},
}

# названия форматов в схеме dash (formats.name_ru, database/dash_views.sql) — модель возвращает их
DB_FORMATS = {
    'Подарки солдатам': {'ru': 'Подарки солдатам', 'en': 'Gifts for soldiers'},
    'Маскировочные сети, окопные свечи и другое': {'ru': 'Маскировочные сети, окопные свечи и другое',
                                                   'en': 'Camouflage nets, trench candles and more'},
    'Гумпомощь': {'ru': 'Гумпомощь', 'en': 'Humanitarian aid'},
    'Встречи с участниками СВО': {'ru': 'Встречи с участниками СВО', 'en': 'Meetings with war veterans'},
    'Музеи и выставки': {'ru': 'Музеи и выставки', 'en': 'Museums and exhibitions'},
    'Концерты': {'ru': 'Концерты', 'en': 'Concerts'},
    'Уроки и классные часы': {'ru': 'Уроки и классные часы', 'en': 'Lessons and class hours'},
    'Другое': {'ru': 'Другое', 'en': 'Other'},
}

# форматы событий (events.category_ids), как в llm_labelling/evaluate_categories.py. В интерфейсе концерты (6,
# 2,6% событий) входят в «Другое» (8): FORMATS — то, что показывается, FORMAT_CODES — коды в базе за каждым
FORMATS = {
    'ru': {1: 'Подарки солдатам', 2: 'Маскировочные сети, окопные свечи и другое', 3: 'Гумпомощь', 4: 'Встречи с участниками СВО',
           5: 'Музеи и выставки', 7: 'Уроки и классные часы', 8: 'Другое'},
    'en': {1: 'Gifts for soldiers', 2: 'Camouflage nets, trench candles and more', 3: 'Humanitarian aid',
           4: 'Meetings with war veterans', 5: 'Museums and exhibitions',
           7: 'Lessons and class hours', 8: 'Other'},
}
FORMAT_SHOWN_AS = {6: 8}
FORMAT_CODES = {k: [k] + [c for c, shown in FORMAT_SHOWN_AS.items() if shown == k] for k in FORMATS['ru']}

# типы учреждений (event_publics.institution_type) показываются как есть, без объединения: школа с детсадом
# и объединения при школе и детсаде — отдельные типы (решение 2026-12-20, единое для всего проекта)
TYPES_RU = {'школа': 'Школа', 'детсад': 'Детский сад', 'школа_детсад': 'Школа с детсадом',
            'объединение при школе': 'Объединение при школе', 'объединение при детсаде': 'Объединение при детсаде',
            'колледж': 'Колледж', 'вуз': 'Университет'}

TYPES_EN = {'школа': 'School', 'детсад': 'Kindergarten', 'школа_детсад': 'School with kindergarten',
            'объединение при школе': 'School-affiliated group', 'объединение при детсаде': 'Kindergarten-affiliated group',
            'колледж': 'College', 'вуз': 'University'}

# Крым и Севастополь: короткое название с пометкой «(аннексирован)» — длинное не помещается в боковой панели
ANNEXED = {'Республика Крым': {'ru': 'Крым', 'en': 'Crimea'},
           'город Севастополь': {'ru': 'Севастополь', 'en': 'Sevastopol'}}

# оккупированные территории Украины — украинские названия с пометкой, а не названия российских «субъектов»
REGIONS_EN = {
    'Алтайский край': 'Altai Krai', 'Амурская область': 'Amur Oblast',
    'Архангельская область': 'Arkhangelsk Oblast', 'Астраханская область': 'Astrakhan Oblast',
    'Белгородская область': 'Belgorod Oblast', 'Брянская область': 'Bryansk Oblast',
    'Владимирская область': 'Vladimir Oblast', 'Волгоградская область': 'Volgograd Oblast',
    'Вологодская область': 'Vologda Oblast', 'Воронежская область': 'Voronezh Oblast',
    'город Москва': 'Moscow', 'город Санкт-Петербург': 'Saint Petersburg',
    'Донецкая Народная Республика': 'Donetsk Oblast (occupied, "DPR")',
    'Еврейская автономная область': 'Jewish Autonomous Oblast', 'Забайкальский край': 'Zabaykalsky Krai',
    'Запорожская область': 'Zaporizhzhia Oblast (occupied part)', 'Ивановская область': 'Ivanovo Oblast',
    'Иркутская область': 'Irkutsk Oblast', 'Кабардино-Балкарская Республика': 'Kabardino-Balkaria',
    'Калининградская область': 'Kaliningrad Oblast', 'Калужская область': 'Kaluga Oblast',
    'Камчатский край': 'Kamchatka Krai', 'Карачаево-Черкесская Республика': 'Karachay-Cherkessia',
    'Кемеровская область': 'Kemerovo Oblast', 'Кировская область': 'Kirov Oblast',
    'Костромская область': 'Kostroma Oblast', 'Краснодарский край': 'Krasnodar Krai',
    'Красноярский край': 'Krasnoyarsk Krai', 'Курганская область': 'Kurgan Oblast',
    'Курская область': 'Kursk Oblast', 'Ленинградская область': 'Leningrad Oblast',
    'Липецкая область': 'Lipetsk Oblast',
    'Луганская Народная Республика': 'Luhansk Oblast (occupied, "LPR")',
    'Магаданская область': 'Magadan Oblast', 'Московская область': 'Moscow Oblast',
    'Мурманская область': 'Murmansk Oblast', 'Ненецкий автономный округ': 'Nenets Autonomous Okrug',
    'Нижегородская область': 'Nizhny Novgorod Oblast', 'Новгородская область': 'Novgorod Oblast',
    'Новосибирская область': 'Novosibirsk Oblast', 'Омская область': 'Omsk Oblast',
    'Оренбургская область': 'Orenburg Oblast', 'Орловская область': 'Oryol Oblast',
    'Пензенская область': 'Penza Oblast', 'Пермский край': 'Perm Krai', 'Приморский край': 'Primorsky Krai',
    'Псковская область': 'Pskov Oblast', 'Республика Адыгея': 'Adygea', 'Республика Алтай': 'Altai Republic',
    'Республика Башкортостан': 'Bashkortostan', 'Республика Бурятия': 'Buryatia',
    'Республика Дагестан': 'Dagestan', 'Республика Ингушетия': 'Ingushetia', 'Республика Калмыкия': 'Kalmykia',
    'Республика Карелия': 'Karelia', 'Республика Коми': 'Komi Republic',
    'Республика Марий Эл': 'Mari El',
    'Республика Мордовия': 'Mordovia', 'Республика Саха (Якутия)': 'Sakha (Yakutia)',
    'Республика Северная Осетия - Алания': 'North Ossetia–Alania', 'Республика Татарстан': 'Tatarstan',
    'Республика Тыва': 'Tuva', 'Республика Хакасия': 'Khakassia', 'Ростовская область': 'Rostov Oblast',
    'Рязанская область': 'Ryazan Oblast', 'Самарская область': 'Samara Oblast',
    'Саратовская область': 'Saratov Oblast', 'Сахалинская область': 'Sakhalin Oblast',
    'Свердловская область': 'Sverdlovsk Oblast', 'Смоленская область': 'Smolensk Oblast',
    'Ставропольский край': 'Stavropol Krai', 'Тамбовская область': 'Tambov Oblast',
    'Тверская область': 'Tver Oblast', 'Томская область': 'Tomsk Oblast', 'Тульская область': 'Tula Oblast',
    'Тюменская область': 'Tyumen Oblast', 'Удмуртская Республика': 'Udmurtia',
    'Ульяновская область': 'Ulyanovsk Oblast', 'Хабаровский край': 'Khabarovsk Krai',
    'Ханты-Мансийский автономный округ - Югра': 'Khanty-Mansi Autonomous Okrug – Yugra',
    'Челябинская область': 'Chelyabinsk Oblast', 'Чеченская Республика': 'Chechnya',
    'Чувашская Республика': 'Chuvashia', 'Чукотский автономный округ': 'Chukotka Autonomous Okrug',
    'Ямало-Ненецкий автономный округ': 'Yamalo-Nenets Autonomous Okrug', 'Ярославская область': 'Yaroslavl Oblast',
}


def Lang():
    return st.session_state.get('lang') or 'ru'


def T(key, **kwargs):
    text = TEXTS[key][Lang()]
    return text.format(**kwargs) if kwargs else text


def FormatName(k):
    k = FORMAT_SHOWN_AS.get(int(k), int(k))
    return FORMATS[Lang()].get(k, str(k))


def FormatNames(ids):
    # концерт и «другое» у одного поста — одно «Другое»
    return ', '.join(dict.fromkeys(FormatName(i) for i in (ids or [])))


def TypeName(value):
    return TYPES_EN.get(value, value) if Lang() == 'en' else TYPES_RU.get(value, value)


def RegionName(value):
    if value in ANNEXED:
        return f"{ANNEXED[value][Lang()]} ({T('annexed')})"
    return REGIONS_EN.get(value, value) if Lang() == 'en' else value


def Number(n):
    # 992 289 / 992,289
    return f'{int(n):,}'.replace(',', ' ' if Lang() == 'ru' else ',')


def Date(d):
    return d.strftime('%d.%m.%Y') if Lang() == 'ru' else d.strftime('%d %b %Y')
