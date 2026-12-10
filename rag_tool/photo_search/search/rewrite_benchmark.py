"""Замер скорости подхода B на разных моделях и настройках: какая модель переписывает запрос достаточно быстро на
CPU (HF Space, 8 vCPU) и не теряет качество описаний.

Для каждого варианта — один прогревочный запрос (загрузка модели и кэш общей части промпта, как в работающем
интерфейсе), затем запросы queries/sanity_queries.csv. В лог по строке на запрос (BENCH {json}: время, токены
промпта и ответа, описания) и итог по варианту (BENCH_SUMMARY). Модели, которых нет в Ollama, скачиваются.
Запускается в Space при переменной REWRITE_BENCH=1 (start.sh); результаты забираются из логов Space.

    python rag_tool/photo_search/search/rewrite_benchmark.py
    python rag_tool/photo_search/search/rewrite_benchmark.py --only qwen3:1.7b
"""
import argparse
import csv
import json
import statistics
import time

import requests

from rewrite import LLM_URL, SANITY, Ask, Texts

WARMUP = 'дети на школьной линейке'
# (модель, описаний на язык, схема JSON, потоки, сколько тестовых запросов). Сначала быстрые модели, чтобы при
# сбое их результаты уже были в логе. Варианты настроек 4B — на первых 5 запросах: только скорость.
VARIANTS = [
    ('gemma3:1b', 3, True, None, None),
    ('qwen3:1.7b', 3, True, None, None),
    ('qwen3:1.7b', 3, True, 8, 5),
    ('qwen3-vl:4b-instruct', 3, True, None, None),   # как сейчас в интерфейсе
    ('qwen3-vl:4b-instruct', 3, True, 8, 5),
    ('qwen3-vl:4b-instruct', 3, False, None, 5),
    ('qwen3-vl:4b-instruct', 2, False, None, 5),
]


def Pull(model):
    r = requests.get(f'{LLM_URL}/api/tags', timeout=30)
    if any(m['name'] == model for m in r.json().get('models', [])):
        return
    start = time.time()
    requests.post(f'{LLM_URL}/api/pull', json={'model': model, 'stream': False}, timeout=3600).raise_for_status()
    print(f'BENCH_PULL {model}: {time.time() - start:.0f} с', flush=True)


def Unload(model):
    # выгрузить модель, чтобы следующий вариант не делил с ней память и процессор
    requests.post(f'{LLM_URL}/api/generate', json={'model': model, 'keep_alive': 0}, timeout=60)


def Run(variant, queries):
    model, n, schema, threads, limit = variant
    name = f'{model} n={n} {"schema" if schema else "json"} threads={threads or "auto"}'
    Pull(model)
    _, warm = Ask(WARMUP, model, n, schema, threads)
    print(f'BENCH_WARMUP {name}: {warm["seconds"]} с (загрузка {warm["load"]} с)', flush=True)
    rows = []
    for query in queries[:limit]:
        try:
            result, stats = Ask(query, model, n, schema, threads)
        except Exception as e:  # noqa: BLE001 — сбой одного запроса не должен останавливать замер
            print('BENCH_ERROR', json.dumps({'variant': name, 'query': query, 'error': str(e)[:300]},
                                            ensure_ascii=False), flush=True)
            continue
        row = {'variant': name, 'query': query, **stats, 'texts': Texts(result)}
        rows.append(row)
        print('BENCH', json.dumps(row, ensure_ascii=False), flush=True)
    if rows:
        seconds = [r['seconds'] for r in rows]
        out_rate = sum(r['output_tokens'] for r in rows) / max(sum(r['output_seconds'] for r in rows), 1e-9)
        prompt_rate = sum(r['prompt_tokens'] for r in rows) / max(sum(r['prompt_seconds'] for r in rows), 1e-9)
        print('BENCH_SUMMARY', json.dumps({
            'variant': name, 'queries': len(rows), 'median_s': statistics.median(seconds), 'max_s': max(seconds),
            'output_tokens_per_s': round(out_rate, 1), 'prompt_tokens_per_s': round(prompt_rate, 1),
            'median_output_tokens': statistics.median(r['output_tokens'] for r in rows),
            'median_prompt_tokens': statistics.median(r['prompt_tokens'] for r in rows)},
            ensure_ascii=False), flush=True)
    Unload(model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', help='только варианты этой модели')
    args = parser.parse_args()
    with open(SANITY, encoding='utf-8') as f:
        queries = [row['query'] for row in csv.DictReader(f)]
    for variant in VARIANTS:
        if args.only and variant[0] != args.only:
            continue
        try:
            Run(variant, queries)
        except Exception as e:  # noqa: BLE001
            print(f'BENCH_ERROR {variant}: {e}', flush=True)
    print('BENCH_DONE', flush=True)
