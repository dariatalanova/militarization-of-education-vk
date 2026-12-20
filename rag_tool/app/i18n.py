"""Русская и английская версии интерфейса: подписи, форматы, типы учреждений, регионы.

Значения в базе (тип учреждения, регион) остаются русскими: в фильтрах выбираются они, переводится только
подпись. Тексты постов и названия пабликов не переводятся.
"""
import streamlit as st

LANGS = {'ru': 'RU', 'en': 'EN'}

TEXTS = {
    'filters': {'ru': 'Фильтры', 'en': 'Filters'},
    'period': {'ru': 'Период', 'en': 'Period'},
    'type': {'ru': 'Тип учреждения', 'en': 'Institution type'},
    'region': {'ru': 'Регион', 'en': 'Region'},
    'annexed': {'ru': 'аннексирован', 'en': 'annexed'},
    'format': {'ru': 'Формат события', 'en': 'Event format'},
    'all': {'ru': 'все', 'en': 'all'},
    'page_search': {'ru': 'Поиск по фото', 'en': 'Photo search'},
    'page_dashboard': {'ru': 'Дашборд', 'en': 'Dashboard'},
    # поиск
    'loading_model': {'ru': 'Загружается модель для запросов (один раз после запуска)…',
                      'en': 'Loading the query model (once after start)…'},
    'query': {'ru': 'Что ищем', 'en': 'What to look for'},
    'query_placeholder': {'ru': 'например: дети плетут маскировочные сети',
                          'en': 'e.g. children weaving camouflage nets'},
    'search_button': {'ru': 'Искать', 'en': 'Search'},
    'precise': {'ru': 'Более точные результаты (дольше, ~{sec} с)', 'en': 'More accurate results (slower, ~{sec} s)'},
    'precise_help': {
        'ru': 'Языковая модель переписывает запрос в несколько коротких описаний того, что может быть на '
              'фото, по-русски и по-английски, и поиск идёт по ним. Обычно находит точнее, особенно для местных '
              'символов и сложных запросов, но ждать дольше.',
        'en': 'A language model rewrites the query into several short descriptions of what a photo may '
              'show, in Russian and English, and the search uses them. Usually more accurate, especially for local '
              'symbols and complex queries, but slower.'},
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
    # подход C: проверка фото моделью
    'verify_button': {'ru': 'Отобрать фото', 'en': 'Select photos'},
    'verify_help': {
        'ru': 'Модель, которая видит изображения, смотрит на каждое фото первых постов выдачи и решает, '
              'показано ли на нём то, что вы ищете: {n} постов, ~{min} мин. Подходящие посты показываются первыми, отклонённые — в '
              'свёрнутом блоке ниже. Это медленно: не уходите со страницы и не меняйте запрос, пока идёт проверка.',
        'en': 'A vision-language model looks at each photo of the top posts and decides whether it '
              'shows what you are looking for: {n} posts, ~{min} min. Matching posts come first, rejected ones are folded below. This is '
              'slow: stay on the page and do not change the query while it runs.'},
    'verify_progress': {'ru': 'Модель проверила {done} из {total} фото, осталось ~{left:.0f} с',
                        'en': 'The model checked {done} of {total} photos, ~{left:.0f} s left'},
    'verify_summary': {
        'ru': 'Модель проверила {checked} постов за {sec:.0f} с: подходят {relevant}, не подошли {rejected}.',
        'en': 'The model checked {checked} posts in {sec:.0f} s: {relevant} match, {rejected} do not.'},
    'verify_failed': {'ru': 'Не удалось проверить {n} фото (не скачались или модель не ответила): их нет в списках.',
                      'en': '{n} photos could not be checked (download or model error) and are not listed.'},
    'verify_reset': {'ru': 'Вернуть всю выдачу без отбора', 'en': 'Back to the full results'},
    'verify_none': {'ru': 'Модель не нашла подходящих фото среди проверенных.',
                    'en': 'The model found no matching photos among those checked.'},
    'verify_rejected': {'ru': 'Не подошли по мнению модели ({n})', 'en': 'Rejected by the model ({n})'},
    'verdict_yes': {'ru': 'модель: подходит ({p:.2f})', 'en': 'model: matches ({p:.2f})'},
    'verdict_no': {'ru': 'модель: не подходит ({p:.2f})', 'en': 'model: no match ({p:.2f})'},
    # дашборд
    'counting': {'ru': 'Считаю…', 'en': 'Calculating…'},
    'events': {'ru': 'События', 'en': 'Events'},
    'events_axis': {'ru': 'события', 'en': 'events'},
    'publics': {'ru': 'Паблики учреждений', 'en': 'Institution publics'},
    'regions': {'ru': 'Регионы', 'en': 'Regions'},
    'no_events': {'ru': 'По этим фильтрам событий нет.', 'en': 'No events for these filters.'},
    'events_by_month': {'ru': 'События по месяцам', 'en': 'Events per month'},
    'share_title': {'ru': 'Доля событий среди всех постов', 'en': 'Share of events among all posts'},
    'share_note': {'ru': 'Знаменатель — все посты пабликов, у которых есть хотя бы одно событие.',
                   'en': 'Denominator: all posts of the publics that have at least one event.'},
    'formats_by_month': {'ru': 'Форматы событий по месяцам', 'en': 'Event formats per month'},
    'formats_note': {'ru': 'У поста может быть несколько форматов, поэтому сумма по форматам больше числа событий.',
                     'en': 'A post can have several formats, so the formats add up to more than the events.'},
    'format_legend': {'ru': 'формат', 'en': 'format'},
    'types_title': {'ru': 'Типы учреждений', 'en': 'Institution types'},
    'regions_title': {'ru': 'Регионы, топ-20', 'en': 'Top 20 regions'},
    'monthly_table': {'ru': 'Таблица по месяцам', 'en': 'Monthly table'},
    'all_events': {'ru': 'все события', 'en': 'all events'},
    'month': {'ru': 'месяц', 'en': 'month'},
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

# типы учреждений в интерфейсе: школа с детсадом и объединения при школе — «школа», объединения при детсаде —
# «детсад»; в базе (event_publics.institution_type) исходные значения
TYPE_SHOWN_AS = {'школа_детсад': 'школа', 'объединение при школе': 'школа', 'объединение при детсаде': 'детсад'}
TYPES_RU = {'школа': 'Школа', 'детсад': 'Детский сад', 'колледж': 'Колледж', 'вуз': 'Университет'}

TYPES_EN = {'школа': 'School', 'детсад': 'Kindergarten', 'колледж': 'College', 'вуз': 'University'}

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


def ShownType(value):
    return TYPE_SHOWN_AS.get(value, value)


def TypeCodes(shown):
    # тип в интерфейсе -> значения в базе
    return [shown] + [v for v, s in TYPE_SHOWN_AS.items() if s == shown]


def TypeSql(column='ep.institution_type'):
    # тот же перевод в SQL (значения — константы из TYPE_SHOWN_AS)
    cases = ' '.join(f"WHEN '{v}' THEN '{s}'" for v, s in TYPE_SHOWN_AS.items())
    return f'CASE {column} {cases} ELSE {column} END'


def TypeName(value):
    value = ShownType(value)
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
