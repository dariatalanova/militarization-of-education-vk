"""Дашборд: события по месяцам, форматам, типам учреждений и регионам с теми же фильтрами, что и поиск."""
import pandas as pd
import plotly.express as px
import streamlit as st

from common import MAIN, SERIES, FilterKey, FromKey, Query
from i18n import FORMAT_SHOWN_AS, FORMATS, Lang, Number, RegionName, T, TypeName, TypeSql

BASE = 'FROM events e JOIN event_publics ep ON ep.owner_id = e.owner_id'


def Where(key, extra=()):
    conditions, params = FromKey(key).Sql()
    conditions = conditions + list(extra)
    return ('WHERE ' + ' AND '.join(conditions)) if conditions else '', params


@st.cache_data(ttl=3600, show_spinner=False)
def Totals(key):
    where, params = Where(key)
    return Query(f"""SELECT count(*) AS events, count(DISTINCT e.owner_id) AS publics,
                            count(DISTINCT ep.region) AS regions {BASE} {where}""", params).iloc[0]


@st.cache_data(ttl=3600, show_spinner=False)
def Monthly(key):
    where, params = Where(key)
    return Query(f"""SELECT date_trunc('month', e.post_date)::date AS month, count(*) AS events
                     {BASE} {where} GROUP BY 1 ORDER BY 1""", params)


@st.cache_data(ttl=3600, show_spinner=False)
def FormatsMonthly(key):
    where, params = Where(key)
    # форматы как в интерфейсе: концерты (6) считаются «Другим» (8), пост с обоими — один раз
    shown = ' '.join(f'WHEN {c} THEN {k}' for c, k in FORMAT_SHOWN_AS.items())
    return Query(f"""SELECT date_trunc('month', e.post_date)::date AS month, f.format, count(*) AS events
                     {BASE} CROSS JOIN LATERAL (SELECT DISTINCT CASE c {shown} ELSE c END AS format
                                                FROM unnest(e.category_ids) AS c) f
                     {where} GROUP BY 1, 2 ORDER BY 1, 2""", params)


@st.cache_data(ttl=3600, show_spinner=False)
def ByColumn(key, column, limit=None):
    where, params = Where(key, [f'{column} IS NOT NULL'])
    return Query(f"""SELECT {column} AS value, count(*) AS events {BASE} {where}
                     GROUP BY 1 ORDER BY 2 DESC {f'LIMIT {int(limit)}' if limit else ''}""", params)


@st.cache_data(ttl=3600, show_spinner=False)
def EventShare(key):
    # доля событий среди всех постов пабликов (posts_monthly, scripts/database/build_posts_meta.sql);
    # знаменатель — только паблики из event_publics, т. е. с хотя бы одним событием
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
    return Query(f"""SELECT pm.month, sum(pm.n_events)::float / nullif(sum(pm.n_posts), 0) AS share
                     FROM posts_monthly pm JOIN event_publics ep ON ep.owner_id = pm.owner_id {where}
                     GROUP BY 1 ORDER BY 1""", params)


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


def Render(filters):
    st.title(T('page_dashboard'))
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

    st.subheader(T('events_by_month'))
    monthly = Monthly(key)
    fig = px.line(monthly, x='month', y='events', color_discrete_sequence=[MAIN], labels={'events': T('events_axis')})
    fig.update_traces(line_width=2, hovertemplate='%{x|%m.%Y}: %{y:,}<extra></extra>')
    st.plotly_chart(Style(fig), width='stretch')

    share = EventShare(key)
    if share is not None and not filters.formats:
        st.subheader(T('share_title'))
        fig = px.line(share, x='month', y='share', color_discrete_sequence=[MAIN])
        fig.update_traces(line_width=2, hovertemplate='%{x|%m.%Y}: %{y:.1%}<extra></extra>')
        fig.update_yaxes(tickformat='.0%', rangemode='tozero')
        st.plotly_chart(Style(fig, 260), width='stretch')
        st.caption(T('share_note'))

    st.subheader(T('formats_by_month'))
    fm = FormatsMonthly(key)
    names = FORMATS[Lang()]
    fm['name'] = fm.format.map(lambda k: names.get(k, k))
    order = list(names.values())
    # цвет закреплён за форматом (формат k — SERIES[k - 1]), а не за местом в списке
    fig = px.line(fm, x='month', y='events', color='name', category_orders={'name': order},
                  color_discrete_map={v: SERIES[k - 1] for k, v in names.items()},
                  labels={'events': T('events_axis'), 'name': T('format_legend')})
    fig.update_traces(line_width=2, hovertemplate='%{y:,}')
    st.plotly_chart(Style(fig, 380), width='stretch')
    st.caption(T('formats_note'))

    left, right = st.columns(2)
    with left:
        st.subheader(T('types_title'))
        types = ByColumn(key, TypeSql())  # школа с детсадом и объединения — в школах и детсадах
        st.plotly_chart(Bars(types, 40 + 34 * len(types), TypeName), width='stretch')
    with right:
        st.subheader(T('regions_title'))
        regions = ByColumn(key, 'ep.region', limit=20)
        st.plotly_chart(Bars(regions, 40 + 26 * len(regions), RegionName), width='stretch')

    with st.expander(T('monthly_table')):
        table = fm.pivot_table(index='month', columns='name', values='events', fill_value=0)
        table.insert(0, T('all_events'), monthly.set_index('month').events)
        table.index.name = T('month')
        st.dataframe(table, width='stretch')
