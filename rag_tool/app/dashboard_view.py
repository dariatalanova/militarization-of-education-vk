"""Ответ на количественный вопрос (CountAnswer) и общий дашборд (Overview).

Количественный вопрос: языковая модель выбирает шаблон запроса и его параметры, SQL собирает код (эксперимент 1,
подход 2, rag_tool/sql/templates.py); если ни один шаблон не подошёл — модель пишет SQL сама (подход 1,
rag_tool/sql/llm_sql.py). Затем по результату — короткий ответ текстом на языке интерфейса (llm_sql.Explain). Своего графика у ответа нет: под ним
tool_view показывает тот же дашборд (Overview) по фильтрам вопроса.
Общий дашборд — пока вопроса нет: мероприятия по месяцам, их доля, типы учреждений, форматы и карта регионов по всем
видимым данным, сеткой по два-три графика в ряд.
"""
import json
import sys

import pandas as pd

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import MAIN, ROOT, FilterKey, FromKey, NoFilters, Options, Query
from i18n import (COLUMNS, DB_FORMATS, FORMAT_SHOWN_AS, FORMATS, TEMPLATE_NAMES, TYPES_RU, Lang, Number, RegionName, T,
                  TypeName)

sys.path.insert(0, str(ROOT / 'rag_tool' / 'sql'))
import llm_sql  # noqa: E402
import templates  # noqa: E402
import router  # noqa: E402  (rag_tool/router.py; путь — в common.py)

# обычное время (модель + база), для подписи у спиннера: модель через API / Ollama в Space (первый вопрос ~20 с)
ASK_SECONDS = 6 if llm_sql.llm.REMOTE else 10
EXPLAIN_SECONDS = 3 if llm_sql.llm.REMOTE else 6  # ответ текстом по результату
MAP_LON, MAP_LAT = [22, 180], [44, 80]  # рамка карты регионов (подобрана по виду; fitbounds ломается на Чукотке)

BASE = 'FROM events e JOIN event_publics ep ON ep.owner_id = e.owner_id'


@st.cache_data(ttl=3600, show_spinner=False, max_entries=50)
def TextIds(patterns, any_):
    # посты, текст которых подходит под шаблоны ILIKE: тексты просматриваются один раз (~4 с), а не в каждом
    # запросе дашборда
    op = 'ANY' if any_ else 'ALL'
    return Query(f'SELECT id FROM events WHERE post_text ILIKE {op}(%(p)s)', {'p': list(patterns)}).id.tolist()


def Where(key, extra=()):
    filters = FromKey(key)
    text = (tuple(filters.text_like), filters.text_any)
    filters.text_like = []
    conditions, params = filters.Sql()
    if text[0]:
        conditions.append('e.id = ANY(%(text_ids)s)')
        params['text_ids'] = TextIds(*text)
    conditions = conditions + list(extra)
    return ('WHERE ' + ' AND '.join(conditions)) if conditions else '', params


@st.cache_data(ttl=3600, show_spinner=False)
def Totals(key):
    where, params = Where(key)
    return Query(f"""SELECT count(*) AS events, count(DISTINCT e.owner_id) AS publics,
                            count(DISTINCT ep.region) AS regions {BASE} {where}""", params).iloc[0]


@st.cache_data(ttl=3600, show_spinner=False)
def Daily(key):
    where, params = Where(key)
    return Query(f"""SELECT e.post_date AS day, count(*) AS events {BASE} {where} GROUP BY 1 ORDER BY 1""", params)


@st.cache_data(ttl=3600, show_spinner=False)
def Monthly(key):
    where, params = Where(key)
    return Query(f"""SELECT date_trunc('month', e.post_date)::date AS month, count(*) AS events
                     {BASE} {where} GROUP BY 1 ORDER BY 1""", params)


@st.cache_data(ttl=3600, show_spinner=False)
def Formats(key):
    where, params = Where(key)
    # форматы как в интерфейсе: концерты (6) считаются «Другим» (8), пост с обоими — один раз
    shown = ' '.join(f'WHEN {c} THEN {k}' for c, k in FORMAT_SHOWN_AS.items())
    return Query(f"""SELECT f.format AS value, count(*) AS events
                     {BASE} CROSS JOIN LATERAL (SELECT DISTINCT CASE c {shown} ELSE c END AS format
                                                FROM unnest(e.category_ids) AS c) f
                     {where} GROUP BY 1 ORDER BY 2 DESC""", params)


@st.cache_data(ttl=3600, show_spinner=False)
def ByColumn(key, column, limit=None):
    where, params = Where(key, [f'{column} IS NOT NULL'])
    return Query(f"""SELECT {column} AS value, count(*) AS events {BASE} {where}
                     GROUP BY 1 ORDER BY 2 DESC {f'LIMIT {int(limit)}' if limit else ''}""", params)


@st.cache_data(ttl=3600, show_spinner=False)
def EventShare(key):
    # доля мероприятий среди всех постов пабликов (posts_monthly, database/build_posts_meta.sql);
    # знаменатель — только паблики из event_publics, т. е. с хотя бы одним мероприятием. С фильтром форматов
    # числитель — мероприятия этих форматов (Monthly), знаменатель тот же: все посты пабликов; так же с поиском
    # по тексту (text_like)
    if not Query("SELECT to_regclass('posts_monthly') IS NOT NULL AS ok").ok.iloc[0]:
        return None
    filters = FromKey(key)
    conditions, params = [], {}
    if filters.date_from:
        conditions.append('pm.month >= date_trunc(\'month\', %(date_from)s::date)')
        params['date_from'] = filters.date_from
    if filters.date_to:
        conditions.append('pm.month <= %(date_to)s::date')
        params['date_to'] = filters.date_to
    if filters.institution_types:
        conditions.append('ep.institution_type = ANY(%(types)s)')
        params['types'] = filters.institution_types
    if filters.regions:
        conditions.append('ep.region = ANY(%(regions)s)')
        params['regions'] = filters.regions
    if filters.exclude_regions:
        conditions.append('coalesce(ep.region, \'\') <> ALL(%(exclude_regions)s)')
        params['exclude_regions'] = filters.exclude_regions
    where = ('WHERE ' + ' AND '.join(conditions)) if conditions else ''
    share = Query(f"""SELECT pm.month, sum(pm.n_events)::float / nullif(sum(pm.n_posts), 0) AS share,
                             sum(pm.n_posts) AS posts
                      FROM posts_monthly pm JOIN event_publics ep ON ep.owner_id = pm.owner_id {where}
                      GROUP BY 1 ORDER BY 1""", params)
    if filters.formats or filters.text_like:
        events = Monthly(key).set_index('month').events
        share['share'] = share.month.map(events).fillna(0) / share.posts.where(share.posts > 0)
    return share[['month', 'share']]


def Style(fig, height=320):
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), hovermode='x unified',
                      legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0, title=None),
                      xaxis_title=None, yaxis_title=None)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor='rgba(128,128,128,0.15)', zeroline=False)
    return fig


def Bars(df, height, label):
    # горизонтальные столбцы, наибольшее сверху; один цвет — это величины, а не категории
    df = df.assign(value=df.value.map(label))
    fig = px.bar(df.iloc[::-1], x='events', y='value', orientation='h', color_discrete_sequence=[MAIN],
                 labels={'events': T('events_axis'), 'value': ''})
    fig.update_traces(hovertemplate='%{y}: %{x:,}<extra></extra>')
    fig = Style(fig, height)
    fig.update_layout(hovermode='closest', bargap=0.25)
    return fig


@st.cache_resource(show_spinner=False)
def RegionShapes():
    # границы регионов, id — название в базе (map/build_regions.py)
    return json.loads((ROOT / 'rag_tool' / 'app' / 'map' / 'regions.geojson').read_text())


@st.cache_resource(show_spinner=False)
def Minors():
    # несовершеннолетние (0–17 лет) по регионам на 1 января 2024 г., Росстат (map/build_minors.py)
    return pd.read_csv(ROOT / 'rag_tool' / 'app' / 'map' / 'minors.csv').set_index('region').minors


def RegionMap(df, height):
    """Карта: регионы, залитые по числу мероприятий на 10 тыс. несовершеннолетних (Minors), — иначе большие регионы
    выделялись бы просто числом жителей. Регионы без мероприятий в выборке — серые, чтобы карта была целой.
    Оккупированных регионов, кроме Крыма, на карте нет."""
    shapes = RegionShapes()
    ids = [f['id'] for f in shapes['features']]
    minors = Minors()
    df = df[df.value.isin(ids) & df.value.isin(minors.index)]
    df = df.assign(name=df.value.map(RegionName), rate=df.events / df.value.map(minors) * 10_000)
    fig = px.choropleth(df, geojson=shapes, locations='value', color='rate', hover_name='name',
                        custom_data=['events'], color_continuous_scale=['#e3eefb', MAIN, '#0b3a75'])
    fig.update_traces(hovertemplate=f"%{{hovertext}}: %{{z:,.1f}} {T('per_minors')} (%{{customdata[0]:,}} "
                                    f"{T('events_axis')})<extra></extra>",
                      marker_line_color='white', marker_line_width=0.4)
    rest = [r for r in ids if r not in set(df.value)]
    if rest:
        grey = go.Choropleth(geojson=shapes, locations=rest, z=[0] * len(rest), text=[RegionName(r) for r in rest],
                             colorscale=[[0, '#e4e4e4'], [1, '#e4e4e4']], showscale=False,
                             marker_line_color='white', marker_line_width=0.4,
                             hovertemplate='%{text}<extra></extra>')
        fig.add_trace(grey)
        fig.data = (fig.data[-1],) + fig.data[:-1]  # серые снизу
    # равновеликая коническая проекция с центром на 100° в. д.: Россия не растягивается, Чукотка не разрывается
    fig.update_geos(visible=False, projection_type='conic equal area', projection_rotation=dict(lon=100, lat=0),
                    projection_parallels=[52, 68], lonaxis_range=MAP_LON, lataxis_range=MAP_LAT,
                    bgcolor='rgba(0,0,0,0)')
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), dragmode=False,
                      separators=', ' if Lang() == 'ru' else '.,',
                      coloraxis_colorbar=dict(title=None, thickness=10, len=0.6, x=0.98, tickformat=',.0f'))
    return fig


@st.cache_resource(show_spinner=False)
def _ReaderConnection():
    return llm_sql.ReaderConnect()


def RouteKey(route):
    # фильтры роутера -> хэшируемый ключ для кэша
    return (route.date_from, route.date_to, route.region, tuple(route.institution_types), tuple(route.formats),
            tuple(route.regions))


@st.cache_data(ttl=3600, show_spinner=False, max_entries=200)
def Solve(question, key):
    # шаблон (подход 2), если не подошёл — SQL модели (подход 1). Модель отвечает детерминированно (temperature 0),
    # поэтому повторный вопрос берётся из кэша
    conn = _ReaderConnection()
    if conn.closed or conn.broken:
        _ReaderConnection.clear()
        conn = _ReaderConnection()
    route = router.Route(route='count', date_from=key[0], date_to=key[1], region=key[2],
                         institution_types=list(key[3]), formats=list(key[4]), regions=list(key[5]))
    return templates.Solve(question, conn, route, Options()[1])


@st.cache_data(ttl=3600, show_spinner=False, max_entries=200)
def Explain(question, key, lang, total=None):
    try:
        return llm_sql.Explain(Solve(question, key), lang, total=total)[0]
    except Exception as e:  # без ответа текстом показывается таблица результата
        print('llm_sql_explain error', repr(e), flush=True)
        return ''


def Labels(df):
    # значения базы — подписи на языке интерфейса (регионы, типы учреждений, форматы)
    df = df.copy()
    for column in df.columns:
        values = set(df[column].dropna().astype(str))
        if column == 'region' or column.startswith('region'):
            df[column] = df[column].map(lambda v: RegionName(v) if isinstance(v, str) else v)
        elif values and values <= set(TYPES_RU):
            df[column] = df[column].map(TypeName)
        elif values and values <= set(DB_FORMATS):
            df[column] = df[column].map(lambda v: DB_FORMATS[v][Lang()])
    return df


def Pretty(column):
    # названия столбцов от модели (events, publics, share…) — на языке интерфейса
    return COLUMNS[column][Lang()] if column in COLUMNS else column.replace('_', ' ')


def Table(answer):
    df = Labels(answer.data)
    return df.rename(columns={c: Pretty(c) for c in df.columns})


def ShowAnswer(answer, text):
    # ответ текстом; своего графика у ответа нет — под ним дашборд по фильтрам вопроса (tool_view), иначе графики
    # повторялись бы. Таблица результата и SQL — внизу страницы (AnswerDetails)
    if answer.error == 'no_sql':
        st.info(T('ask_refused', why=answer.title))
    elif answer.error:
        st.error(T('ask_failed', error=answer.error))
    elif answer.data.empty:
        st.info(T('ask_empty'))
    elif text:
        st.markdown(text)
    else:  # модель не написала ответ — показывается сама таблица
        st.dataframe(Table(answer), width='stretch', hide_index=True)


def AnswerDetails(answer, text):
    """Внизу страницы, под дашбордом: таблица результата (если в ней больше одной строки: одно число уже есть
    в ответе) и SQL-запрос модели, в свёрнутых блоках — чтобы ответ можно было проверить."""
    if answer.error != 'no_sql' and not answer.error and text and len(answer.data) > 1:
        with st.expander(T('ask_table')):
            st.dataframe(Table(answer), width='stretch', hide_index=True)
            if answer.truncated:
                st.caption(T('ask_truncated', n=Number(len(answer.data))))
    with st.expander(T('ask_sql')):
        if answer.approach == 2:
            st.caption(T('ask_template', name=TEMPLATE_NAMES[answer.template][Lang()]))
        else:
            st.caption(T('ask_llm_sql'))
        for attempt in answer.attempts:
            st.code(attempt['sql'] or '—', language='sql')
            if attempt['error']:
                st.caption(attempt['error'])


def CountAnswer(question, route, filters=None):
    """Количественный вопрос: шаблон запроса (подход 2 эксперимента 1) или, если ни один не подошёл, SQL модели
    (подход 1); база считает, модель пишет ответ текстом. route — фильтры роутера (их учитывает шаблон).
    filters(answer) -> фильтры дашборда под ответом: его итог передаётся модели как общее число мероприятий.
    Возвращает (answer, text, фильтры дашборда)."""
    key = RouteKey(route)
    with st.spinner(T('ask_thinking', sec=ASK_SECONDS)):
        answer = Solve(question, key)
    dashboard = filters(answer) if filters else NoFilters()
    text = ''
    if not answer.error and answer.data is not None and not answer.data.empty:
        with st.spinner(T('ask_explaining', sec=EXPLAIN_SECONDS)):
            total = int(Totals(FilterKey(dashboard)).events) if filters else answer.total
            text = Explain(question, key, Lang(), total)
    ShowAnswer(answer, text)
    return answer, text, dashboard


def Overview(filters=None, title=None, note=''):
    """Дашборд: без фильтров — общий по всем видимым данным (пока вопроса нет), с фильтрами — тот же дашборд по
    фильтрам из вопроса (под ответом на количественный вопрос). Сетка: в первом ряду линии (мероприятия по дням
    и их доля среди всех постов по месяцам), во втором столбцы (типы учреждений и форматы), ниже карта регионов
    (на 10 тыс. несовершеннолетних)."""
    filters = filters or NoFilters()
    st.subheader(title or T('overview_title'))
    if note:
        st.caption(note)
    key = FilterKey(filters)
    with st.spinner(T('counting')):
        totals = Totals(key)
    a, b, c = st.columns(3)
    a.metric(T('events'), Number(totals.events))
    b.metric(T('publics'), Number(totals.publics))
    c.metric(T('regions'), totals.regions)
    if not totals.events:
        st.info(T('no_events'))
        return
    st.divider()  # итоги отдельно от сетки графиков

    # график из одной точки, одного столбца или одного региона не показывается; оставшийся в ряду — на всю ширину
    lines = 280
    daily, share = Daily(key), EventShare(key)
    Row([(T('events_by_day'), DayLine(daily, lines)) if len(daily) > 1 else None,
         (T('share_title'), ShareLine(share, lines)) if share is not None and len(share) > 1 else None])

    types, formats = ByColumn(key, 'ep.institution_type'), Formats(key)
    bars = 40 + 34 * max(len(types), len(formats))  # одна высота у обоих графиков ряда
    names = FORMATS[Lang()]
    Row([(T('types_title'), Bars(types, bars, TypeName)) if len(types) > 1 else None,
         (T('formats_title'), Bars(formats, bars, lambda k: names.get(k, k))) if len(formats) > 1 else None])

    regions = ByColumn(key, 'ep.region')
    Row([(T('regions_title'), RegionMap(regions, 520)) if len(regions) > 1 else None])


def DayLine(daily, height):
    fig = px.line(daily, x='day', y='events', color_discrete_sequence=[MAIN], labels={'events': T('events_axis')})
    fig.update_traces(line_width=1, hovertemplate='%{x|%d.%m.%Y}: %{y:,}<extra></extra>')
    return Style(fig, height)


def ShareLine(share, height):
    fig = px.line(share, x='month', y='share', color_discrete_sequence=[MAIN])
    fig.update_traces(line_width=2, hovertemplate='%{x|%m.%Y}: %{y:.1%}<extra></extra>')
    fig.update_yaxes(tickformat='.0%', rangemode='tozero')
    return Style(fig, height)


def Row(charts):
    """Ряд дашборда: [(заголовок, график) или None]; None (график из одного элемента) пропускается."""
    charts = [c for c in charts if c]
    if not charts:
        return
    boxes = st.columns(len(charts), gap='large') if len(charts) > 1 else [st.container()]
    for box, (title, fig) in zip(boxes, charts):
        with box:
            st.markdown(f'##### {title}')
            st.plotly_chart(fig, width='stretch')
