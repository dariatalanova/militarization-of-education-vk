"""Инструмент целиком: одно поле вопроса. Роутер (rag_tool/router.py) решает, как на него отвечать, и достаёт из
вопроса фильтры (период, регион, типы учреждений):

- количественный вопрос — запрос по шаблону (если ни один не подошёл — SQL, который пишет модель) и ответ текстом
  (dashboard_view.CountAnswer, эксперимент 1), под ним — тот же дашборд, что до вопроса, но по фильтрам из вопроса (с форматами) и по поиску
  по тексту из SQL модели (посты, где упоминается Юнармия и т. п.);
- качественный — ближайшие посты и ответ модели со ссылками на них (posts_view, эксперимент 2);
- и о числах, и о том, что делали («сколько … и какие …», путь both) — сверху число и ответ по постам, ниже
  дашборд и найденные посты (Numbers);
- по фото — поиск фото (search_view, эксперимент 3).

Тип вопроса определяет только роутер, переключателя нет. Фильтры из вопроса показаны подписью; в количественном
вопросе их учитывает сам SQL, а дашборд под ответом строится по ним. Пока вопроса нет — общий дашборд. Без языковой модели (локально на Mac) роутера нет:
показывается поиск по фото.
"""
from datetime import date

import streamlit as st

import dashboard_view
import posts_view
import search_view
from common import HIDDEN_REGIONS, Options
from i18n import EXAMPLES, Date, FormatName, Lang, RegionName, T, TypeName
from search import Filters

import llm  # noqa: E402  (rag_tool/llm.py; путь — в common.py)
import router  # noqa: E402
import llm_sql  # noqa: E402  (rag_tool/sql/llm_sql.py; путь — в dashboard_view.py)
import templates  # noqa: E402  (rag_tool/sql/templates.py)


@st.cache_data(ttl=3600, show_spinner=False, max_entries=500)
def Route(question):
    return router.Ask(question, Options()[1])


def RouteFilters(route, formats=False):
    # форматы — только для дашборда (formats=True): в поиске постов и фото фильтр по формату отбросил бы нужные посты
    return Filters(date_from=route.date_from, date_to=route.date_to, institution_types=route.institution_types,
                   regions=list(route.regions), exclude_regions=HIDDEN_REGIONS,
                   formats=route.formats if formats else [])


def FiltersCaption(route, formats=False):
    parts = []
    if route.date_from or route.date_to:
        start, end = (Date(date.fromisoformat(d)) if d else '…' for d in (route.date_from, route.date_to))
        parts.append(f'{start} – {end}')
    if route.region_group:
        parts.append(T('group_' + route.region_group, n=len(route.regions)))
    elif route.region:
        parts.append(RegionName(route.region))
    elif route.region_asked:
        parts.append(T('region_not_found', region=route.region_asked))
    parts += [TypeName(t) for t in route.institution_types]
    if formats:
        parts += list(dict.fromkeys(FormatName(f) for f in route.formats))
    return T('filters_from_question', filters=', '.join(parts)) if parts else ''


def Ask(question, llm_ready):
    # новый вопрос: роутер выбирает путь (без модели — поиск по фото)
    if llm_ready:
        with st.spinner(T('routing')):
            route = Route(question)
    else:
        route = router.Route(route='photos')
    st.session_state['asked'] = (question, route)
    for k in ('result', 'photo_key'):
        st.session_state.pop(k, None)


def Numbers(question, route, llm_ready, with_posts):
    """Количественный вопрос (count) или вопрос о числах и о том, что делали (both): сверху число (SQL модели и ответ
    текстом), для both под ним — ответ по постам; ниже дашборд по фильтрам вопроса, для both — найденные посты;
    на дне — таблица и SQL."""
    # фильтры роутера и поиск по тексту из SQL модели (Юнармия, Движение первых…): дашборд и посты — те же посты,
    # что посчитал запрос, иначе дашборд показывал бы все данные. Итог дашборда модель получает как общее число
    def DashboardFilters(answer):
        filters = RouteFilters(route, formats=True)
        filters.text_like, filters.text_any = llm_sql.TextPatterns(answer.sql) if not answer.error else ([], False)
        if answer.params.get('regions'):  # шаблон сравнивает названные регионы — дашборд по ним же
            filters.regions = answer.params['regions']
        return filters

    answer, text, filters = dashboard_view.CountAnswer(question, route, DashboardFilters)
    patterns, any_ = filters.text_like, filters.text_any
    if with_posts:
        post_filters = RouteFilters(route)
        post_filters.text_like, post_filters.text_any = patterns, any_
        slot = st.container()  # ответ по постам — под числом, но считается после того, как посты показаны
        with slot:
            key, posts = posts_view.Find(question, post_filters)
    st.divider()
    notes = [FiltersCaption(route, formats=True)]
    if answer.params.get('regions'):
        notes.append(', '.join(RegionName(r) for r in answer.params['regions']))
    if patterns:
        words = (' ' + T('or') + ' ').join(f"«{p.strip('%').replace('%', '…')}»" for p in patterns)
        notes.append(T('mentions', words=words))
    dashboard_view.Overview(filters, T('dashboard_for_question'), ' · '.join(n for n in notes if n) or T('no_filters'))
    if with_posts and posts is not None:
        st.divider()
        posts_view.PostsList(question, key, posts)
    st.divider()
    dashboard_view.AnswerDetails(answer, text)  # таблица и SQL — на дне страницы
    if with_posts and posts is not None:
        with slot:
            posts_view.AnswerBox(question, key, posts, llm_ready)


def Render():
    st.title(T('app_title'))
    llm_ready = llm.Ready()
    with st.form('ask', border=False):
        field, button = st.columns([6, 1], vertical_alignment='bottom')
        question = field.text_input(T('question'), placeholder=T('question_placeholder'), label_visibility='collapsed')
        submitted = button.form_submit_button(T('ask_button'), type='primary', width='stretch')
    example = st.pills(T('examples'), EXAMPLES[Lang()], key='example',
                       label_visibility='collapsed')
    if example and example != st.session_state.get('example_done'):
        st.session_state['example_done'] = example
        question, submitted = example, True
    question = (question or '').strip()
    if submitted and question:
        Ask(question, llm_ready)

    if 'asked' not in st.session_state:
        dashboard_view.Overview()
        return
    question, route = st.session_state['asked']
    st.markdown(f'### {question}')
    notes = [] if llm_ready else [T('router_unavailable')]
    if route.route != 'count' and FiltersCaption(route):
        notes.append(FiltersCaption(route))
    if notes:
        st.caption(' · '.join(notes))

    if route.route in ('count', 'both'):
        if not llm_ready:
            st.warning(T('ask_unavailable'))
            return
        Numbers(question, route, llm_ready, with_posts=route.route == 'both')
    elif route.route == 'posts':
        # известное название в вопросе (Юнармия, Движение первых…) — только посты, где оно упоминается: по одной
        # близости векторов находились и посты без него
        filters, names = RouteFilters(route), templates.Known(question, [])
        if names:
            filters.text_like = [templates.Pattern(n) for n in names]
            filters.text_any = True
            st.caption(T('mentions', words=(' ' + T('or') + ' ').join(f'«{n}»' for n in names)))
        posts_view.Render(question, filters, llm_ready)
    else:
        search_view.Render(question, RouteFilters(route))
