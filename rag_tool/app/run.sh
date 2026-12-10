#!/bin/bash
# Запуск интерфейса только на этом компьютере: адрес localhost (не виден в локальной сети),
# без отправки статистики использования Streamlit. Открыть: http://localhost:8501
# С SSH-туннелем к базе:  DB_HOST=localhost DB_PORT=5433 rag_tool/app/run.sh
cd "$(dirname "$0")/../.." || exit 1
exec .venv/bin/streamlit run rag_tool/app/app.py \
    --server.address localhost --server.headless true --browser.gatherUsageStats false "$@"
