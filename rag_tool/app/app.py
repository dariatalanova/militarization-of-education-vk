"""Интерфейс инструмента: один вопрос — ответ числом и графиком, постами или фото (tool_view.py).
Запуск — rag_tool/app/run.sh (см. README)."""
import streamlit as st

import tool_view
from common import STYLE, LanguageSwitch

st.set_page_config(page_title='Schools and the war', layout='wide')
st.html(STYLE)

LanguageSwitch()  # над заголовком: от языка зависят все подписи
tool_view.Render()
