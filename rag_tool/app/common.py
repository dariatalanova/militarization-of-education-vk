"""Общее для страниц интерфейса: соединение с базой, язык и фильтры, цвета графиков."""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import psycopg
import streamlit as st
from pgvector.psycopg import register_vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'rag_tool' / 'photo_search' / 'search'))
sys.path.insert(0, str(ROOT / 'scripts' / 'database'))
from db import Connect  # noqa: E402
from search import Filters  # noqa: E402
from i18n import FORMAT_CODES, FORMATS, LANGS, Lang, RegionName, ShownType, T, TypeCodes, TypeName  # noqa: E402

DATE_MIN, DATE_MAX = date(2022, 1, 1), date(2026, 6, 30)

# не показываются в интерфейсе (фильтр, дашборд, поиск): оккупированные части Донецкой, Луганской, Запорожской и
# Херсонской областей Украины; в данных остаются. Крым показывается с пометкой «аннексирован» (i18n.ANNEXED)
HIDDEN_REGIONS = ['Донецкая Народная Республика', 'Луганская Народная Республика', 'Запорожская область',
                  'Херсонская область']

# категориальные цвета в фиксированном порядке (формат k всегда получает цвет k), один цвет для величин
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
MAIN = SERIES[0]

# длинные названия (форматы, регионы) переносятся на вторую строку в списках фильтров и в выбранных значениях,
# а не обрезаются многоточием
STYLE = """<style>
/* строка списка фиксированной высоты (40 px): две строки текста с плотным интервалом */
[data-testid="stMultiSelectDropdown"] [role="option"] > div {
  white-space: normal; overflow: visible; text-overflow: clip; line-height: 1.15;
}
/* выбранное значение: перенос вместо многоточия, плашка растёт по высоте */
[data-testid="stMultiSelectTagsContainer"] [data-tag] {
  height: auto; max-width: calc(100% - 8px); padding: 2px 6px; margin-right: 2px;
}
/* поле ввода рядом с плашкой не уходит на отдельную пустую строку */
[data-testid="stMultiSelectTagsContainer"] [data-tag] ~ input,
[data-testid="stMultiSelectTagsContainer"] [role="group"] ~ input { min-width: 1px; width: 1px; flex: 1 1 1px; padding: 0; margin: 0; }
[data-testid="stMultiSelectTagsContainer"] [data-tag] > span {
  white-space: normal; overflow: visible; text-overflow: clip; line-height: 1.2;
}
</style>"""


@st.cache_resource(show_spinner=False)
def _Connection():
    # autocommit: каждый запрос — отдельная транзакция, SET LOCAL в поиске действует только на поиск
    conn = Connect(autocommit=True)
    register_vector(conn)
    return conn


def Conn():
    conn = _Connection()
    if conn.closed or conn.broken:
        _Connection.clear()
        conn = _Connection()
    return conn


def Query(sql, params=None):
    # запрос -> DataFrame; при обрыве соединения (туннель, сон ноутбука) — одно переподключение
    for attempt in range(2):
        try:
            cur = Conn().execute(sql, params or {})
            return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
        except psycopg.OperationalError:
            _Connection.clear()
            if attempt:
                raise


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def Options():
    types = Query("""SELECT ep.institution_type, count(*) AS n FROM events e
                     JOIN event_publics ep ON ep.owner_id = e.owner_id GROUP BY 1 ORDER BY 2 DESC""")
    regions = Query('SELECT DISTINCT region FROM event_publics WHERE kept AND region IS NOT NULL ORDER BY 1')
    # типы как в интерфейсе (i18n.TYPE_SHOWN_AS), по числу событий
    types = types.groupby(types.institution_type.map(ShownType)).n.sum().sort_values(ascending=False)
    return types.index.tolist(), [r for r in regions.region if r not in HIDDEN_REGIONS]


def LanguageSwitch():
    # над заголовком страницы, до всех подписей: от языка зависят названия страниц и фильтров
    st.segmented_control('Language', list(LANGS), format_func=LANGS.get, default='ru', key='lang',
                         label_visibility='collapsed')


def SidebarFilters():
    # фильтры в боковой панели, общие для всех страниц (значения хранятся в session_state по key);
    # в фильтрах выбираются значения из базы (по-русски), переводится только подпись
    types, regions = Options()
    st.sidebar.header(T('filters'))
    period = st.sidebar.date_input(T('period'), value=(DATE_MIN, DATE_MAX), min_value=DATE_MIN, max_value=DATE_MAX,
                                   format='DD.MM.YYYY', key='period')
    chosen_types = st.sidebar.multiselect(T('type'), types, format_func=TypeName, key='types', placeholder=T('all'))
    chosen_regions = st.sidebar.multiselect(T('region'), sorted(regions, key=RegionName), format_func=RegionName,
                                            key='regions',
                                            placeholder=T('all'))
    formats = st.sidebar.multiselect(T('format'), list(FORMATS['ru']),
                                     format_func=lambda k: FORMATS[Lang()][k], key='formats',
                                     placeholder=T('all'))
    date_from = period[0] if len(period) > 0 else DATE_MIN
    date_to = period[1] if len(period) > 1 else DATE_MAX
    return Filters(
        date_from=None if date_from == DATE_MIN else date_from.isoformat(),
        date_to=None if date_to == DATE_MAX else date_to.isoformat(),
        institution_types=[c for t in chosen_types for c in TypeCodes(t)], regions=chosen_regions,
        exclude_regions=HIDDEN_REGIONS,
        formats=sorted(c for k in formats for c in FORMAT_CODES[k]))  # «Другое» = коды 8 и 6 (концерты)


def FilterKey(filters):
    # фильтры -> хэшируемый ключ для st.cache_data
    return (filters.date_from, filters.date_to, tuple(filters.institution_types), tuple(filters.regions),
            tuple(filters.formats), tuple(filters.exclude_regions))


def FromKey(key):
    return Filters(key[0], key[1], list(key[2]), list(key[3]), list(key[4]), list(key[5]))
