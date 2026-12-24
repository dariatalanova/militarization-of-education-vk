"""Ответ на качественный вопрос: ближайшие к вопросу посты (эксперимент 2, подход A — baseline,
text_search/retrieve.py) и ответ модели со ссылками на них (answer.py).

Сначала показываются посты, потом над ними появляется ответ модели (~30–60 с в Space). Номера в ответе — номера
постов в списке. Как и в поиске по фото, название паблика и ссылка на пост не показываются.
"""
import streamlit as st

from common import Conn, FilterKey, FromKey
from i18n import Date, FormatNames, RegionName, T, TypeName

import answer  # noqa: E402  (rag_tool/answer.py; путь — в common.py)

SHOWN = answer.POSTS  # постов в списке: все, по которым пишет модель
ANSWER_SECONDS = 15 if answer.llm.REMOTE else 50  # ответ модели (оценка), для подписи у спиннера: API / Ollama в Space
PREVIEW = 400       # знаков текста поста до «Показать весь текст»


@st.cache_resource(show_spinner=False)
def LoadEncoder():
    from encoder import Encode
    Encode(['прогрев'])
    return True


@st.cache_data(ttl=3600, show_spinner=False, max_entries=200)
def Retrieve(question, key):
    from retrieve import SearchPosts
    posts = SearchPosts(question, filters=FromKey(key), limit=SHOWN, conn=Conn())
    print('posts', {'mode': posts.attrs['mode'], **{k: round(v, 2) for k, v in posts.attrs['times'].items()}},
          flush=True)
    return posts


@st.cache_data(ttl=3600, show_spinner=False, max_entries=200)
def Generate(question, key):
    return answer.Generate(question, Retrieve(question, key))


def Post(i, post, cited):
    with st.container(border=True):
        region = RegionName(post.region) if post.region else T('no_region')
        mark = ' ·  ✓ ' + T('cited') if i in cited else ''
        st.caption(f'**[{i}]** {Date(post.post_date)} · {TypeName(post.institution_type)} · {region}{mark}')
        if post.category_ids:
            st.caption(f'{T("formats_label")}: {FormatNames(post.category_ids)}')
        text = ' '.join(str(post.post_text or '').split())
        if len(text) <= PREVIEW:
            st.write(text or '—')
        else:
            st.write(text[:PREVIEW].rsplit(' ', 1)[0] + ' …')
            with st.expander(T('full_text')):
                st.write(post.post_text)


def Find(question, filters):
    """Посты к вопросу: (ключ фильтров, DataFrame) или (ключ, None), если ничего не нашлось (тогда показано info)."""
    key = FilterKey(filters)
    with st.spinner(T('loading_text_model')):
        LoadEncoder()
    with st.spinner(T('searching_posts')):
        posts = Retrieve(question, key)
    if posts.empty:
        st.info(T('no_posts'))
        return key, None
    return key, posts


def PostsList(question, key, posts):
    cited = st.session_state.get('cited', {}).get((question, key), [])
    st.markdown(f'**{T("posts_title")}**')
    for i, post in enumerate(posts.itertuples(), 1):
        Post(i, post, cited)


def AnswerBox(question, key, posts, llm_ready):
    """Ответ модели по постам в рамке. Вызывается внутри контейнера над постами, после того как они показаны."""
    if not llm_ready:
        st.warning(T('answer_unavailable'))
        return
    with st.spinner(T('answering', sec=ANSWER_SECONDS)):
        result = Generate(question, key)
    with st.container(border=True):
        st.markdown(result.text)
        st.caption(T('answer_note', n=min(answer.POSTS, len(posts))))
    if (question, key) not in st.session_state.setdefault('cited', {}):
        st.session_state['cited'][(question, key)] = result.cited
        st.rerun()  # отметить процитированные посты в списке


def Render(question, filters, llm_ready):
    key, posts = Find(question, filters)
    if posts is None:
        return
    slot = st.container()  # ответ модели — над постами, но считается после того, как посты показаны
    PostsList(question, key, posts)
    with slot:
        AnswerBox(question, key, posts, llm_ready)
