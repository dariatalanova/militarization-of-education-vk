"""Общий вызов языковой модели инструмента: роутер (router.py), SQL (sql/llm_sql.py, sql/templates.py), ответ по
найденным постам (answer.py). Поиск по фото (photo_search/search/rewrite.py, подход B) вызывает свою модель сам и
остаётся на локальной qwen3-vl:4b (с ней посчитаны результаты эксперимента 3).

Два способа (выбирается переменными окружения):
- API (если задан LLM_API_KEY): OpenRouter или другой сервис с OpenAI-совместимым /chat/completions (LLM_API_URL,
  по умолчанию https://openrouter.ai/api/v1), модель LLM_API_MODEL (по умолчанию qwen/qwen3-235b-a22b-2507 —
  открытая Qwen3-235B-A22B Instruct, решено 2026-12-24: 4B на процессоре писала слабые ответы, а API стоит ~1–2 $
  за тысячу вопросов). Только у поставщиков, которые не сохраняют запросы для обучения (data_collection: deny) и
  поддерживают JSON-схему ответа. В статистике — стоимость запроса в долларах (cost) от OpenRouter.
- Ollama (родной API /api/chat): LLM_URL (по умолчанию http://localhost:11434), LLM_MODEL (qwen3-vl:4b-instruct),
  LLM_THREADS. В Space Ollama держит несколько слотов кэша (OLLAMA_NUM_PARALLEL в space/start.sh) и выбирает слот с
  самым длинным общим началом промпта, поэтому общая часть промпта каждой задачи считается один раз.
"""
import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / '.env')

API_KEY = os.environ.get('LLM_API_KEY', '')
API_URL = os.environ.get('LLM_API_URL', 'https://openrouter.ai/api/v1').rstrip('/')
REMOTE = bool(API_KEY)  # модель через API, а не Ollama

LLM_URL = re.sub(r'/v1/?$', '', os.environ.get('LLM_URL', 'http://localhost:11434').rstrip('/'))
LLM_MODEL = (os.environ.get('LLM_API_MODEL') or 'qwen/qwen3-235b-a22b-2507') if REMOTE else \
    os.environ.get('LLM_MODEL', 'qwen3-vl:4b-instruct')
LLM_THREADS = int(os.environ['LLM_THREADS']) if os.environ.get('LLM_THREADS') else None
RETRY_STATUS = {408, 429, 500, 502, 503, 504}


@lru_cache(maxsize=None)
def Thinks(model):
    # модель Ollama умеет рассуждать (qwen3): тогда рассуждения отключаются параметром think, с ними в разы медленнее
    r = requests.post(f'{LLM_URL}/api/show', json={'model': model}, timeout=30)
    r.raise_for_status()
    return 'thinking' in r.json().get('capabilities', [])


def Strict(schema):
    # строгая JSON-схема для API: у каждого объекта additionalProperties false (иначе strict отклоняется)
    if isinstance(schema, dict):
        schema = {k: Strict(v) for k, v in schema.items()}
        if schema.get('type') == 'object':
            schema.setdefault('additionalProperties', False)
    return schema


def ApiChat(messages, schema, num_predict, model):
    """Запрос к API (OpenAI-совместимый /chat/completions) -> (текст, статистика)."""
    body = {'model': model, 'messages': messages, 'temperature': 0, 'seed': 0, 'max_tokens': num_predict,
            'provider': {'data_collection': 'deny', 'require_parameters': bool(schema)}, 'usage': {'include': True}}
    if schema:
        body['response_format'] = {'type': 'json_schema',
                                   'json_schema': {'name': 'answer', 'strict': True, 'schema': Strict(schema)}}
    start = time.time()
    for attempt in range(3):  # перегрузка или сбой у поставщика — ещё две попытки
        r = requests.post(f'{API_URL}/chat/completions', json=body, timeout=180,
                          headers={'Authorization': f'Bearer {API_KEY}'})
        if r.status_code in RETRY_STATUS and attempt < 2:
            time.sleep(2 + 4 * attempt)
            continue
        r.raise_for_status()
        break
    data = r.json()
    if data.get('error'):
        raise RuntimeError(f"LLM API: {data['error'].get('message', data['error'])}")
    usage = data.get('usage') or {}
    stats = {'seconds': round(time.time() - start, 1), 'prompt_tokens': usage.get('prompt_tokens', 0),
             'prompt_seconds': 0.0, 'output_tokens': usage.get('completion_tokens', 0),
             'cost': float(usage.get('cost') or 0)}
    return data['choices'][0]['message'].get('content') or '', stats


def Chat(messages, schema=None, num_predict=600, model=None):
    """Сообщения -> (текст ответа, статистика). schema — JSON-схема ответа (ответ — строка JSON)."""
    model = model or LLM_MODEL
    if REMOTE:
        return ApiChat(messages, schema, num_predict, model)
    options = {'temperature': 0, 'seed': 0, 'num_predict': num_predict}
    if LLM_THREADS:
        options['num_thread'] = LLM_THREADS
    body = {'model': model, 'messages': messages, 'stream': False, 'keep_alive': -1, 'options': options}
    if schema:
        body['format'] = schema
    if Thinks(model):
        body['think'] = False
    start = time.time()
    r = requests.post(f'{LLM_URL}/api/chat', json=body, timeout=600)
    r.raise_for_status()
    data = r.json()
    ns = 1e9  # Ollama отдаёт длительности в наносекундах
    stats = {'seconds': round(time.time() - start, 1), 'prompt_tokens': data.get('prompt_eval_count', 0),
             'prompt_seconds': round(data.get('prompt_eval_duration', 0) / ns, 1),
             'output_tokens': data.get('eval_count', 0), 'cost': 0.0}
    return data['message']['content'], stats


def Json(messages, schema, num_predict=600, model=None):
    """Сообщения -> (dict по схеме, статистика)."""
    text, stats = Chat(messages, schema, num_predict, model)
    text = re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$', '', text)  # на случай ответа в блоке кода
    return json.loads(text), stats


_ready = {}


def Ready(model=None):
    # API: ключ действует (проверка раз в 10 минут); Ollama: поднята и модель на месте
    if REMOTE:
        if time.time() - _ready.get('at', 0) > 600:
            try:
                r = requests.get(f'{API_URL}/key', headers={'Authorization': f'Bearer {API_KEY}'}, timeout=10)
                _ready.update(ok=r.ok, at=time.time())
            except requests.RequestException:
                _ready.update(ok=False, at=time.time() - 540)  # сеть: повторить через минуту
        return _ready['ok']
    try:
        r = requests.get(f'{LLM_URL}/api/tags', timeout=5)
        return r.ok and any(m['name'] == (model or LLM_MODEL) for m in r.json().get('models', []))
    except requests.RequestException:
        return False
