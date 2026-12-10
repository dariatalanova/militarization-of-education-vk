"""Интерфейс инструмента: поиск по фото. Запуск — rag_tool/app/run.sh (см. README).

Дашборд (dashboard_view.py) пока скрыт: страница сохранена и вернётся, когда понадобится.
"""
import streamlit as st

import search_view
from common import STYLE, LanguageSwitch, SidebarFilters

st.set_page_config(page_title='Schools and the war: VK', layout='wide')
st.html(STYLE)

LanguageSwitch()  # над заголовком страницы и до подписей фильтров
filters = SidebarFilters()
search_view.Render(filters)
