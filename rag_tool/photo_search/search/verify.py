"""Подход C: VLM проверяет кандидатов подхода B и переранжирует их. Для каждого фото модель отвечает, показано ли
на нём то, что ищет запрос; оценка — вероятность ответа «yes» среди «yes»/«no» по logprobs первого токена (если
их нет — 1 или 0 по самому ответу). Модели даётся исходный запрос и, для местных терминов, их обычный внешний вид
из глоссария rewrite.py.

С ключом LLM_API_KEY (rag_tool/llm.py, с 2026-12-24) модель — Qwen3-VL-235B-A22B-Instruct через API (VLM_API_MODEL,
по умолчанию qwen/qwen3-vl-235b-a22b-instruct: старшая модель того же семейства Qwen3-VL), только у поставщиков,
которые отдают logprobs (require_parameters) и не сохраняют запросы для обучения; фото проверяются параллельно
(API_THREADS), ~1 с на фото. Фото уходят поставщику (как JPEG до MAX_SIDE px), лица в них не размыты: размытие —
только для показа в интерфейсе.

Без ключа модель — Qwen3-VL-4B-Instruct (официальный GGUF Qwen, Q4_K_M + проектор изображений mmproj) в llama.cpp
(llama-server, OpenAI-совместимый API), а не в Ollama: Ollama приводит каждое фото к ~1000 токенов, и на CPU
проверка одного фото шла ~30 с; в llama-server число токенов на фото ограничивается (--image-max-tokens,
VLM_IMAGE_TOKENS). Выбрано 256 токенов и проектор F16 (замер 01–02.12.2026, README). Переменные окружения: VLM_URL (по умолчанию http://localhost:8081), для замера — VLM_DIR (папка
с GGUF), LLAMA_SERVER (путь к llama-server). Сервер запускает start.sh в Space.

Фото скачиваются по ссылкам VK в несколько потоков, пока модель проверяет предыдущие, и уменьшаются до MAX_SIDE:
меньше передавать, а до числа токенов VLM_IMAGE_TOKENS их всё равно уменьшает llama-server.

    python rag_tool/photo_search/search/verify.py "окопные свечи" --top 20       # поиск B + проверка, нужна база
    python rag_tool/photo_search/search/verify.py --bench                         # замер в Space (VERIFY_BENCH=1)
"""
import argparse
import base64
import csv
import io
import json
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image

from rewrite import SANITY, Glossary, llm

VLM_URL = os.environ.get('VLM_URL', 'http://localhost:8081').rstrip('/')
VLM_DIR = Path(os.environ.get('VLM_DIR', '/opt/vlm'))
LLAMA_SERVER = os.environ.get('LLAMA_SERVER', '/opt/llama/llama-server')
MAX_SIDE = 768   # px по длинной стороне при скачивании
YES_MIN = 0.5    # с какой вероятности «yes» фото считается подходящим
VLM_API_MODEL = os.environ.get('VLM_API_MODEL') or 'qwen/qwen3-vl-235b-a22b-instruct'
API_THREADS = 8  # фото, которые проверяются через API одновременно

SYSTEM = """You check photos from VK posts of Russian schools, kindergartens and colleges about \
military-patriotic events. You get a search query and a photo. Answer "yes" if the photo clearly shows what the \
query asks for: its main objects, people or actions are visible. Answer "no" if the photo shows something else, \
or only a text, a poster or an inscription with these words instead of the thing itself. Answer with one word: \
yes or no."""


def Prompt(query):
    # описания из глоссария — как термин обычно выглядит, а не обязательные признаки: с «зелёными и коричневыми
    # полосками» как условием модель отклоняла белые зимние маскировочные сети
    terms = Glossary(query)
    text = f'Search query: {query}'
    if terms:
        text += ('\n\nLocal terms in this query and how they usually look (other colors and variants count too):\n'
                 + '\n'.join(f'- {t}' for t in terms))
    return text + '\n\nDoes the photo show what the query asks for? Answer yes or no.'


def LoadImage(url, side=MAX_SIDE):
    # фото по ссылке -> JPEG в base64, длинная сторона не больше side
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    image = Image.open(io.BytesIO(r.content)).convert('RGB')
    image.thumbnail((side, side))
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=90)
    return base64.b64encode(buffer.getvalue()).decode()


def YesProbability(choice):
    # вероятность «yes» среди «yes»/«no» по logprobs первого токена; без logprobs — по тексту ответа
    content = (choice.get('logprobs') or {}).get('content') or []
    if content:
        first = content[0]
        p = {'yes': 0.0, 'no': 0.0}
        for c in first.get('top_logprobs') or [first]:
            word = c.get('token', '').strip().lower()
            if word in p:
                p[word] += math.exp(c['logprob'])
        if p['yes'] + p['no'] > 0:
            return p['yes'] / (p['yes'] + p['no']), True
    answer = (choice.get('message', {}).get('content') or '').strip().lower()
    return (1.0 if answer.startswith('yes') else 0.0), False


def ApiJudge(query, image):
    """Одно фото через API -> (вероятность «yes», статистика). Только поставщики с logprobs."""
    body = {'model': VLM_API_MODEL, 'messages': Messages(query, image), 'temperature': 0, 'seed': 0, 'max_tokens': 1,
            'logprobs': True, 'top_logprobs': 5, 'usage': {'include': True},
            'provider': {'data_collection': 'deny', 'require_parameters': True}}
    start = time.time()
    for attempt in range(3):  # перегрузка или сбой у поставщика — ещё две попытки
        r = requests.post(f'{llm.API_URL}/chat/completions', json=body, timeout=120,
                          headers={'Authorization': f'Bearer {llm.API_KEY}'})
        if r.status_code in llm.RETRY_STATUS and attempt < 2:
            time.sleep(2 + 4 * attempt)
            continue
        r.raise_for_status()
        break
    data = r.json()
    if data.get('error'):
        raise RuntimeError(str(data['error'])[:200])
    choice = data['choices'][0]
    p, from_logprobs = YesProbability(choice)
    usage = data.get('usage') or {}
    return p, {'seconds': round(time.time() - start, 2), 'prompt_tokens': usage.get('prompt_tokens', 0),
               'cost': float(usage.get('cost') or 0), 'logprobs': from_logprobs,
               'answer': (choice.get('message', {}).get('content') or '').strip()}


def Messages(query, image):
    return [{'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{image}'}},
                {'type': 'text', 'text': Prompt(query)}]}]


def Judge(query, image, url=VLM_URL):
    """Одно фото (base64 JPEG) -> (вероятность «yes», статистика). С ключом API — через API, иначе llama-server."""
    if llm.REMOTE and url == VLM_URL:
        return ApiJudge(query, image)
    body = {'messages': Messages(query, image),
            'temperature': 0, 'seed': 0, 'max_tokens': 1, 'logprobs': True, 'top_logprobs': 5}
    start = time.time()
    r = requests.post(f'{url}/v1/chat/completions', json=body, timeout=300)
    r.raise_for_status()
    data = r.json()
    choice = data['choices'][0]
    p, from_logprobs = YesProbability(choice)
    timings = data.get('timings', {})
    stats = {'seconds': round(time.time() - start, 2), 'prompt_tokens': timings.get('prompt_n', 0),
             'prompt_seconds': round(timings.get('prompt_ms', 0) / 1000, 2), 'logprobs': from_logprobs,
             'answer': (choice.get('message', {}).get('content') or '').strip()}
    return p, stats


def Verify(query, urls, url=VLM_URL):
    """Проверка фото по порядку: на каждое фото (номер, вероятность «yes» или None, если фото не скачалось или
    модель не ответила, статистика). Генератор: интерфейс показывает прогресс после каждого фото."""
    def Check(future):
        return Judge(query, future.result(), url)

    remote = llm.REMOTE and url == VLM_URL
    with ThreadPoolExecutor(8) as pool, ThreadPoolExecutor(API_THREADS if remote else 1) as judges:
        images = [pool.submit(LoadImage, u) for u in urls]
        # через API фото проверяются параллельно; результаты отдаются по порядку
        checks = [judges.submit(Check, f) for f in images]
        for i, future in enumerate(checks):
            try:
                p, stats = future.result()
            except Exception as e:  # noqa: BLE001 — одно битое фото не должно останавливать проверку
                yield i, None, {'error': str(e)[:200]}
                continue
            yield i, p, stats


def Ready(url=VLM_URL):
    if llm.REMOTE and url == VLM_URL:
        return llm.Ready()
    try:
        return requests.get(f'{url}/health', timeout=5).ok
    except requests.RequestException:
        return False


def Rerank(posts, scores):
    """Выдача (по посту на строку, лучшее фото) + оценки первых len(scores) постов -> проверенные посты: сначала
    подходящие по убыванию вероятности, потом остальные; колонки verdict (вероятность) и relevant."""
    checked = posts.head(len(scores)).copy()
    checked['verdict'] = scores
    checked = checked[checked.verdict.notna()]
    checked['relevant'] = checked.verdict >= YES_MIN
    checked = checked.sort_values(['relevant', 'verdict', 'similarity'], ascending=False).reset_index(drop=True)
    checked.attrs = posts.attrs
    return checked


def StartServer(image_tokens, mmproj, port):
    # отдельный llama-server для одного варианта замера; возвращает процесс, когда сервер готов. Проектор, которого
    # нет на диске (start.sh скачивает только рабочий), скачивается
    from huggingface_hub import hf_hub_download
    model = next(VLM_DIR.glob('*Q4_K_M.gguf'))
    projector = hf_hub_download('Qwen/Qwen3-VL-4B-Instruct-GGUF', f'mmproj-Qwen3VL-4B-Instruct-{mmproj}.gguf',
                                local_dir=VLM_DIR)
    process = subprocess.Popen(
        [LLAMA_SERVER, '-m', str(model), '--mmproj', projector,
         '--host', '127.0.0.1', '--port', str(port), '-t', '8', '-c', '4096', '-np', '1', '--jinja',
         '--image-max-tokens', str(image_tokens)],
        env=dict(os.environ, LD_LIBRARY_PATH=str(Path(LLAMA_SERVER).parent)),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(300):
        if Ready(f'http://127.0.0.1:{port}'):
            return process
        if process.poll() is not None:
            raise RuntimeError(f'llama-server завершился с кодом {process.returncode}')
        time.sleep(1)
    process.kill()
    raise RuntimeError('llama-server не поднялся за 5 мин')


def Bench(queries, top, variants):
    # одни и те же фото (первые top постов поиска B) для всех вариантов: по строке на фото (VERIFY ...) и итог
    from search import SIM_MIN, SearchPhotos
    candidates = {}
    for query in queries:
        posts = SearchPhotos(query, approach='B', limit=300, best_per_post=True)
        candidates[query] = posts[posts.similarity >= SIM_MIN['B']].head(top)
    for image_tokens, mmproj in variants:
        name = f'{image_tokens} tokens, mmproj {mmproj}'
        try:
            process = StartServer(image_tokens, mmproj, 8090)
        except Exception as e:  # noqa: BLE001
            print('VERIFY_ERROR', name, e, flush=True)
            continue
        url = 'http://127.0.0.1:8090'
        Judge('прогрев', LoadImage(candidates[queries[0]].url.iloc[0]), url)
        all_seconds = []
        for query, posts in candidates.items():
            for i, p, stats in Verify(query, list(posts.url), url):
                row = posts.iloc[i]
                print('VERIFY', json.dumps({'variant': name, 'query': query, 'rank': i + 1, 'yes': p,
                                            'similarity': round(float(row.similarity), 3), 'url': row.url,
                                            **stats}, ensure_ascii=False), flush=True)
                if 'seconds' in stats:
                    all_seconds.append(stats['seconds'])
        process.terminate()
        process.wait()
        if all_seconds:
            all_seconds.sort()
            print('VERIFY_SUMMARY', json.dumps({
                'variant': name, 'photos': len(all_seconds), 'median_s': all_seconds[len(all_seconds) // 2],
                'max_s': all_seconds[-1]}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('query', nargs='?')
    parser.add_argument('--top', type=int, default=20)
    parser.add_argument('--bench', action='store_true', help='запросы sanity_queries.csv, первые 8 постов каждого')
    parser.add_argument('--variants', default='256:F16',
                        help='варианты замера: токенов на фото:проектор через запятую, например 256:F16,256:Q8_0')
    args = parser.parse_args()
    if args.bench:
        with open(SANITY, encoding='utf-8') as f:
            queries = [row['query'] for row in csv.DictReader(f)]
        variants = [(int(v.split(':')[0]), v.split(':')[1]) for v in args.variants.split(',')]
        Bench(queries, 8, variants)
        print('VERIFY_DONE', flush=True)
    elif args.query:
        from search import SIM_MIN, SearchPhotos
        posts = SearchPhotos(args.query, approach='B', limit=300, best_per_post=True)
        posts = posts[posts.similarity >= SIM_MIN['B']].head(args.top)
        for i, p, stats in Verify(args.query, list(posts.url)):
            print(i + 1, p, stats, posts.url.iloc[i], flush=True)
