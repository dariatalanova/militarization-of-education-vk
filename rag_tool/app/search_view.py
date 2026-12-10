"""Страница поиска по фото (эксперимент 3): подход A, по переключателю — B (переписывание запроса моделью); после
поиска B в блоке запроса появляется кнопка подхода C: VLM проверяет лучшие фото первых VERIFY_TOP постов
(verify.py), подходящие показываются первыми, отклонённые — в свёрнутом блоке.

Выдача: от каждого поста одно самое похожее фото; посты по убыванию сходства, по PAGE за раз (кнопка «Показать
ещё»). Слабые совпадения не показываются: сходство лучшего фото поста не ниже SIM_MIN (search.py, свой порог
для A и B).
"""
import time

import streamlit as st

from common import Conn
from faces import BlurAll
from i18n import Date, FormatNames, RegionName, T, TypeName
from search import SIM_MIN, SearchPhotos

REWRITE_SECONDS = 10  # подход B в Space целиком: переписывание ~4 с (8 потоков) + векторы 6 описаний + поиск (01.12)
VERIFY_TOP = 30       # сколько постов проверяет VLM в подходе C: первая страница выдачи, ~3,5 мин
VERIFY_SECONDS = 7    # секунд на фото в подходе C (Space, llama-server, 256 токенов на фото: 5–8 с, 02.12)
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


def VlmReady():
    from verify import Ready
    return Ready()


def Search(query, precise, filters):
    approach, warning = 'A', None
    if precise:
        if LlmReady():
            approach = 'B'
        else:
            warning = T('llm_unavailable')
    start = time.time()
    with st.spinner(T('rewriting') if approach == 'B' else T('searching')):
        posts = SearchPhotos(query, approach=approach, filters=filters, limit=POOL, conn=Conn(), best_per_post=True)
    posts.attrs['times']['total'] = time.time() - start
    # время в логи Space (без текста запроса) — по нему уточняется подсказка REWRITE_SECONDS
    print('search', approach, {k: round(v, 1) for k, v in posts.attrs['times'].items()}, flush=True)
    found = posts[posts.similarity >= SIM_MIN[approach]].reset_index(drop=True)
    found.attrs = posts.attrs
    st.session_state['result'] = (found, warning)
    st.session_state['shown'] = PAGE
    st.session_state.pop('verified', None)


def RunVerify(posts, slot):
    # подход C: проверка с прогрессом (slot — место в блоке запроса); результат — проверенные посты в session_state['verified']
    from verify import Rerank, Verify
    top = posts.head(VERIFY_TOP)
    bar = slot.progress(0.0, text=T('verify_progress', done=0, total=len(top), left=len(top) * VERIFY_SECONDS))
    scores, start = [None] * len(top), time.time()
    for i, p, _ in Verify(posts.attrs['query'], list(top.url)):
        scores[i] = p
        done = i + 1
        left = (time.time() - start) / done * (len(top) - done)
        bar.progress(done / len(top), text=T('verify_progress', done=done, total=len(top), left=left))
    seconds = time.time() - start
    print('verify', {'photos': len(top), 'total': round(seconds, 1)}, flush=True)
    checked = Rerank(top, scores)
    checked.attrs = dict(posts.attrs, verify_seconds=seconds, verify_failed=sum(p is None for p in scores))
    st.session_state['verified'] = checked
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
        line = f'{T("similarity")}: {post.similarity:.3f}'
        if 'verdict' in post.index:
            line += ' · ' + T('verdict_yes' if post.relevant else 'verdict_no', p=post.verdict)
        meta.caption(line)
        with meta.expander(T('post_text')):
            st.write(post.post_text or '—')


def CanVerify():
    # сколько постов текущей выдачи может проверить VLM; 0 — кнопки нет (не B, пусто, уже проверено, нет модели)
    if 'result' not in st.session_state or 'verified' in st.session_state:
        return 0
    posts = st.session_state['result'][0]
    if posts.attrs.get('approach') != 'B' or posts.empty or not VlmReady():
        return 0
    return min(VERIFY_TOP, len(posts))


def Render(filters):
    st.title(T('page_search'))
    with st.spinner(T('loading_model')):
        LoadEncoder()

    found = CanVerify()
    with st.form('search'):
        query = st.text_input(T('query'), placeholder=T('query_placeholder'))
        precise = st.toggle(T('precise', sec=REWRITE_SECONDS), help=T('precise_help'), key='precise')
        buttons = st.container(horizontal=True)
        submitted = buttons.form_submit_button(T('search_button'), type='primary')
        verify = False
        if found:
            verify = buttons.form_submit_button(
                T('verify_button'), key='verify',
                help=T('verify_help', n=found, min=max(1, round(found * VERIFY_SECONDS / 60))))
        slot = st.empty()  # прогресс проверки
    query = query.strip()
    if submitted and query:
        Search(query, precise, filters)
        st.rerun()  # форма нарисована до поиска: кнопка проверки появится при повторном проходе
    if verify:
        # запрос в поле изменили и сразу нажали проверку: сначала поиск B по новому запросу
        if query and query != st.session_state['result'][0].attrs['query']:
            Search(query, True, filters)
        if CanVerify():
            RunVerify(st.session_state['result'][0], slot)
        st.rerun()
    if 'result' not in st.session_state:
        return

    posts, warning = st.session_state['result']
    if warning:
        st.warning(warning)
    rewrites = posts.attrs.get('rewrites')
    if rewrites:
        with st.expander(T('rewrites_title')):
            ru, en = st.columns(2)
            ru.markdown('\n'.join(f'- {s}' for s in rewrites['ru']))
            en.markdown('\n'.join(f'- {s}' for s in rewrites['en']))
    if posts.empty:
        st.info(T('nothing_found'))
        return

    if 'verified' in st.session_state:
        Verified(st.session_state['verified'])
        return
    List(posts)


def List(posts):
    shown = min(st.session_state.get('shown', PAGE), len(posts))
    photos = Photos(posts.head(shown))
    for i, post in posts.head(shown).iterrows():
        Post(i, post, photos)
    st.caption(T('shown_of', shown=shown, total=len(posts)))
    if shown < len(posts) and st.button(T('show_more')):
        st.session_state['shown'] = shown + PAGE
        st.rerun()


def Verified(checked):
    # выдача подхода C: подходящие по мнению модели, ниже — свёрнутые отклонённые
    relevant, rejected = checked[checked.relevant], checked[~checked.relevant]
    a = checked.attrs
    st.success(T('verify_summary', checked=len(checked), relevant=len(relevant), rejected=len(rejected),
                 sec=a['verify_seconds']))
    if a.get('verify_failed'):
        st.caption(T('verify_failed', n=a['verify_failed']))
    if st.button(T('verify_reset')):
        st.session_state.pop('verified')
        st.session_state['shown'] = PAGE
        st.rerun()
    if relevant.empty:
        st.info(T('verify_none'))
    else:
        List(relevant.reset_index(drop=True))
    if not rejected.empty:
        with st.expander(T('verify_rejected', n=len(rejected))):
            photos = Photos(rejected)
            for i, post in rejected.reset_index(drop=True).iterrows():
                Post(i, post, photos)
