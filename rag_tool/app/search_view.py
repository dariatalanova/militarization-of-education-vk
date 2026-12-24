"""Ответ на вопрос по фото (эксперимент 3): в инструменте только подход B — языковая модель переписывает запрос
в описания фото (rewrite.py). По оценке 2 (rag_tool/docs/evaluation_photo_search_api.csv) B лучше A, а C добавляет к B
немного и незначимо, поэтому A остался только запасным (модель недоступна или ошиблась), а C — в verify.py для
экспериментов, без кнопки в интерфейсе (с 2026-12-24).

Выдача: от каждого поста одно самое похожее фото; посты по убыванию сходства, по PAGE за раз (кнопка «Показать
ещё»). Слабые совпадения не показываются: сходство лучшего фото поста не ниже SIM_MIN (search.py, свой порог
для A и B).
"""
import time

import streamlit as st

from common import Conn, FilterKey
from faces import BlurAll
from i18n import Date, FormatNames, RegionName, T, TypeName
from search import SIM_MIN, SearchPhotos

POOL = 300            # фото из индекса до отбора лучшего фото поста (600 с узким фильтром чаще уходит в точный перебор, ~10 с)
PAGE = 30             # постов за раз


@st.cache_resource(show_spinner=False)
def LoadEncoder():
    from text_encoder import Encode
    Encode(['прогрев'])  # первый проход модели заметно медленнее следующих
    return True


def LlmReady():
    from rewrite import Ready
    return Ready()


def Search(query, filters):
    # подход B; если модель недоступна или ответила ошибкой — подход A с предупреждением
    approach, warning = ('B', None) if LlmReady() else ('A', T('llm_unavailable'))
    start = time.time()
    with st.spinner(T('rewriting') if approach == 'B' else T('searching')):
        try:
            posts = SearchPhotos(query, approach=approach, filters=filters, limit=POOL, conn=Conn(), best_per_post=True)
        except Exception as e:
            if approach == 'A':
                raise
            print('search B failed', type(e).__name__, str(e)[:200], flush=True)
            approach, warning = 'A', T('llm_unavailable')
            posts = SearchPhotos(query, approach=approach, filters=filters, limit=POOL, conn=Conn(), best_per_post=True)
    posts.attrs['times']['total'] = time.time() - start
    # время в логи Space (без текста запроса)
    print('search', approach, {k: round(v, 1) for k, v in posts.attrs['times'].items()}, flush=True)
    found = posts[posts.similarity >= SIM_MIN[approach]].reset_index(drop=True)
    found.attrs = posts.attrs
    st.session_state['result'] = (found, warning)
    st.session_state['shown'] = PAGE


def Photos(posts):
    # фото постов с размытыми лицами (faces.py); исходные ссылки в страницу не попадают
    with st.spinner(T('blurring')):
        return BlurAll(posts.url)


def Post(i, post, photos):
    with st.container(border=True):
        image, meta = st.columns([1, 2])
        if post.url:
            photo = photos.get(post.url)
            if photo:
                image.image(photo, width='stretch')
            else:
                image.caption(T('photo_unavailable'))
        region = RegionName(post.region) if post.region else T('no_region')
        meta.caption(f'{i + 1}. {Date(post.post_date)} · {TypeName(post.institution_type)} · {region}')
        if post.category_ids:
            meta.caption(f'{T("formats_label")}: {FormatNames(post.category_ids)}')
        meta.caption(f'{T("similarity")}: {post.similarity:.3f}')
        with meta.expander(T('post_text')):
            st.write(post.post_text or '—')


def Render(query, filters):
    """Ответ на вопрос по фото: поиск подходом B (без модели — A)."""
    with st.spinner(T('loading_model')):
        LoadEncoder()
    key = (query, FilterKey(filters))
    if st.session_state.get('photo_key') != key:
        Search(query, filters)
        st.session_state['photo_key'] = key

    posts, warning = st.session_state['result']
    if warning:
        st.warning(warning)
    if posts.empty:
        st.info(T('nothing_found'))
    else:
        List(posts)
    Rewrites(posts)


def Rewrites(posts):
    # описания подхода B — внизу страницы, под выдачей
    rewrites = posts.attrs.get('rewrites')
    if rewrites:
        with st.expander(T('rewrites_title')):
            ru, en = st.columns(2)
            ru.markdown('\n'.join(f'- {s}' for s in rewrites['ru']))
            en.markdown('\n'.join(f'- {s}' for s in rewrites['en']))


def List(posts):
    shown = min(st.session_state.get('shown', PAGE), len(posts))
    photos = Photos(posts.head(shown))
    for i, post in posts.head(shown).iterrows():
        Post(i, post, photos)
    st.caption(T('shown_of', shown=shown, total=len(posts)))
    if shown < len(posts) and st.button(T('show_more')):
        st.session_state['shown'] = shown + PAGE
        st.rerun()
