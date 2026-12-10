#!/bin/sh
# Запуск в Space: Ollama (подход B) и llama-server (подход C) в фоне, потом интерфейс
ollama serve > /tmp/ollama.log 2>&1 &

# в фоне: скачать Qwen3-VL-4B-Instruct для подхода C (официальный GGUF Qwen: Q4_K_M + проектор изображений
# VLM_MMPROJ, ~3,2 GB, ~20 с) и запустить llama-server: не больше VLM_IMAGE_TOKENS токенов на фото, 8 потоков
(
  python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-VL-4B-Instruct-GGUF', \
local_dir='$VLM_DIR', allow_patterns=['Qwen3VL-4B-Instruct-Q4_K_M.gguf', 'mmproj-Qwen3VL-4B-Instruct-$VLM_MMPROJ.gguf'])" > /tmp/vlm-download.log 2>&1
  echo "VLM: модель скачана"
  LD_LIBRARY_PATH=/opt/llama exec $LLAMA_SERVER -m $VLM_DIR/Qwen3VL-4B-Instruct-Q4_K_M.gguf \
    --mmproj $VLM_DIR/mmproj-Qwen3VL-4B-Instruct-$VLM_MMPROJ.gguf --host 127.0.0.1 --port 8081 -t 8 -c 4096 -np 1 \
    --jinja --image-max-tokens $VLM_IMAGE_TOKENS > /tmp/vlm.log 2>&1
) &

# в фоне: дождаться Ollama и заранее загрузить модель в память, чтобы первый запрос B не ждал загрузки, и один раз
# переписать запрос: общая часть промпта попадает в кэш Ollama, следующие запросы её не пересчитывают.
# Переменные Space: REWRITE_SELFTEST=1 — профиль сходства A и B (по нему выбран порог SIM_MIN, search.py);
# REWRITE_BENCH=1 — замер скорости B на разных моделях (rewrite_benchmark.py); VERIFY_BENCH=1 — замер подхода C
# (verify.py --bench). Результаты — в логах Space
(
  for i in $(seq 1 60); do ollama list > /dev/null 2>&1 && break; sleep 1; done
  curl -s http://127.0.0.1:11434/api/generate -d "{\"model\": \"$LLM_MODEL\", \"keep_alive\": -1}" > /dev/null
  cd rag_tool/photo_search/search
  python -c "from rewrite import Ask; Ask('прогрев')" > /dev/null 2>&1
  echo "Ollama: модель $LLM_MODEL загружена"
  if [ "$REWRITE_BENCH" = "1" ]; then
    python rewrite_benchmark.py
  fi
  if [ "$VERIFY_BENCH" = "1" ]; then
    # замер ждёт, пока рабочий llama-server поднимется (значит, модель скачана)
    for i in $(seq 1 300); do curl -sf $VLM_URL/health > /dev/null && break; sleep 2; done
    python verify.py --bench
  fi
  if [ "$REWRITE_SELFTEST" = "1" ]; then
    python similarity_profile.py --null --approach A B
  fi
) &

# serve.py — тот же streamlit run, но модель запросов начинает грузиться сразу, а не при первом посещении
exec python rag_tool/app/space/serve.py --server.port 8501 --server.address 0.0.0.0 \
  --server.headless true --browser.gatherUsageStats false
