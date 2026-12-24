#!/bin/sh
# Запуск в Space: Ollama в фоне, потом интерфейс. С секретом LLM_API_KEY все модели — через API (rag_tool/llm.py),
# и Ollama не запускается. Подхода C (проверка фото моделью, verify.py) в интерфейсе нет с 2026-12-24, поэтому нет
# и llama-server с его моделью
if [ -z "$LLM_API_KEY" ]; then
# несколько слотов кэша: у роутера, SQL, ответа по постам и подхода B свои промпты, Ollama выбирает слот с самым
# длинным общим началом, и общая часть промпта каждой задачи считается один раз (а не после каждой чужой задачи)
OLLAMA_NUM_PARALLEL=4 OLLAMA_CONTEXT_LENGTH=4096 ollama serve > /tmp/ollama.log 2>&1 &
fi

# в фоне: дождаться Ollama и заранее загрузить модель в память, чтобы первый запрос B не ждал загрузки, и один раз
# переписать запрос: общая часть промпта попадает в кэш Ollama, следующие запросы её не пересчитывают.
# Переменные Space: REWRITE_SELFTEST=1 — профиль сходства A и B (по нему выбран порог SIM_MIN, search.py);
# REWRITE_BENCH=1 — замер скорости B на разных моделях (rewrite_benchmark.py); SQL_SELFTEST=1 — вопросы к данным (шаблоны: rag_tool/sql/templates.py --selftest); TOOL_SELFTEST=1 — роутер
# и ответ по постам (router.py --selftest, answer.py). Результаты — в логах Space
(
  cd rag_tool/photo_search/search
  if [ -z "$LLM_API_KEY" ]; then
    for i in $(seq 1 60); do ollama list > /dev/null 2>&1 && break; sleep 1; done
    curl -s http://127.0.0.1:11434/api/generate -d "{\"model\": \"$LLM_MODEL\", \"keep_alive\": -1}" > /dev/null
    python -c "from rewrite import Ask; Ask('прогрев')" > /dev/null 2>&1
    echo "Ollama: модель $LLM_MODEL загружена"
  fi
  if [ "$REWRITE_BENCH" = "1" ]; then
    python rewrite_benchmark.py
  fi
  if [ "$TOOL_SELFTEST" = "1" ]; then
    # роутер на вопросах ROUTER_SELFTEST и ответ по постам на одном вопросе: выбор пути, фильтры, время — в логи
    python /app/rag_tool/router.py --selftest
    python /app/rag_tool/answer.py "Что дети пишут в письмах солдатам?" "Как колледжи помогают фронту в 2025 году?"
  fi
  if [ "$SQL_SELFTEST" = "1" ]; then
    # эксперимент 1, подход 2 (шаблоны, запасной вариант — подход 1): вопросы к данным, шаблон, SQL и ответы — в логи
    python /app/rag_tool/sql/templates.py --selftest
  fi
  if [ "$REWRITE_SELFTEST" = "1" ]; then
    python similarity_profile.py --null --approach A B
  fi
) &

# serve.py — тот же streamlit run, но модель запросов начинает грузиться сразу, а не при первом посещении
exec python rag_tool/app/space/serve.py --server.port 8501 --server.address 0.0.0.0 \
  --server.headless true --browser.gatherUsageStats false
