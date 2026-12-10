# Образ приватного HF Space с интерфейсом (собирается на Hugging Face; файлы кладёт deploy.py)
FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /app

# Ollama и модель для подхода B (rewrite.py), ~3,3 GB: скачивается при сборке, в образ, а не в репозиторий Space
ENV OLLAMA_MODELS=/opt/ollama/models OLLAMA_HOST=127.0.0.1:11434 OLLAMA_KEEP_ALIVE=-1 OLLAMA_NUM_PARALLEL=1 \
    LLM_URL=http://127.0.0.1:11434 LLM_MODEL=qwen3-vl:4b-instruct LLM_THREADS=8
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates zstd \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL https://ollama.com/install.sh | sh
RUN mkdir -p $OLLAMA_MODELS && (ollama serve > /tmp/ollama-build.log 2>&1 &) \
    && for i in $(seq 1 60); do ollama list > /dev/null 2>&1 && break; sleep 1; done \
    && ollama pull $LLM_MODEL && chown -R user /opt/ollama

# llama.cpp (llama-server) для подхода C (verify.py): в отличие от Ollama, ограничивает число токенов на фото.
# Готовая сборка для CPU x64 (сама выбирает вариант под процессор); версия закреплена. Сама модель (GGUF, ~3,6 GB)
# скачивается при запуске Space (start.sh), а не в образ: с ней выкладка образа на сборщике HF падала по памяти
ARG LLAMA_BUILD=b12900
# отдельным слоем, а не в apt-get выше: правка той строки сбрасывает кэш слоя Ollama, и его повторная выкладка
# не помещается в память сборщика HF (OOMKilled)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libssl3 && rm -rf /var/lib/apt/lists/*
ENV LLAMA_SERVER=/opt/llama/llama-server VLM_DIR=/home/user/vlm VLM_URL=http://127.0.0.1:8081 VLM_IMAGE_TOKENS=256 \
    VLM_MMPROJ=F16
RUN curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_BUILD/llama-$LLAMA_BUILD-bin-ubuntu-x64.tar.gz \
    | tar xz -C /opt && mv /opt/llama-$LLAMA_BUILD /opt/llama

# torch только для CPU: колесо с CUDA из PyPI в разы больше и здесь не нужно
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# веса модели запросов (2,5 GB) из репозитория моделей HF: в сам Space они не влезают (лимит 1 GB).
# Отдельным слоем, чтобы правка кода не скачивала их заново. Токен (секрет сборки HF_TOKEN) нужен,
# только если репозиторий модели приватный
RUN --mount=type=secret,id=HF_TOKEN,mode=0444,required=false \
    python -c "import os; from huggingface_hub import snapshot_download; \
f = '/run/secrets/HF_TOKEN'; token = open(f).read().strip() if os.path.exists(f) else None; \
snapshot_download('daritalan/metaclip2-h378-text', local_dir='/app/data/models/metaclip2-h378-text', \
                  token=token, allow_patterns=['*.json', '*.safetensors'])" \
    && chown -R user /app/data
# OpenCV для размытия лиц (faces.py) — отдельно от requirements.txt: его правка заново собрала бы слой с весами
# выше (2,5 GB), и выкладка образа могла бы не поместиться в память сборщика HF
RUN pip install --no-cache-dir --no-deps opencv-python-headless==5.1.0.95
COPY --chown=user . /app

USER user
ENV HOME=/home/user PYTHONUNBUFFERED=1
EXPOSE 8501
CMD ["sh", "rag_tool/app/space/start.sh"]
