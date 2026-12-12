"""
Эмбеддинги текстов постов-событий моделью BAAI/bge-m3 (encoder.py) для текстового поиска (эксперимент 2).

    python rag_tool/text_search/embed_posts.py embed --out /scratch/$USER/embeddings/bge_m3_posts \
        --events /scratch/$USER/final/events.csv.gz
    python rag_tool/text_search/embed_posts.py merge --out /scratch/$USER/embeddings/bge_m3_posts

embed: тексты всех постов events.csv.gz (или первых --limit, для проверки) сортируются по длине и делятся на шарды по
--shard-size постов: emb_XXXXX.npy (float16, N × 1024, L2-нормированы) + ids_XXXXX.csv (event_id в том же порядке).
Порядок и границы шардов детерминированы, поэтому скрипт можно прервать и запустить снова: готовые шарды
(есть ids_XXXXX.csv) пропускаются. Посты на кусочки не режутся: 99 % короче ~700 токенов, длиннее encoder.MAX_TOKENS
обрезаются (их число пишется в лог и в meta.json).

merge: шарды -> merged/embeddings.npy (float16, N × 1024) + merged/ids.csv (row, event_id); проверяет, что посчитаны
все посты и что нормы векторов ~1. Это вход scripts/database/load_post_embeddings.py.
"""
import argparse
import glob
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import encoder  # noqa: E402

log = logging.getLogger('embed_posts')


def Clean(text):
    # лишние пробелы и переносы строк только тратят токены
    return ' '.join(str(text).split()) if isinstance(text, str) else ''


def Posts(args):
    # все посты в детерминированном порядке: по убыванию длины текста, при равной длине — по id
    events = pd.read_csv(args.events, usecols=['id', 'post_text'], dtype={'id': str, 'post_text': str})
    if args.limit:
        events = events.head(args.limit)
    events['text'] = events.post_text.map(Clean)
    events['n'] = events.text.str.len()
    events = events.sort_values(['n', 'id'], ascending=[False, True], kind='stable').reset_index(drop=True)
    empty = int((events.n == 0).sum())
    if empty:
        log.warning('пустых текстов: %d (их векторы — векторы пустой строки)', empty)
    return events[['id', 'text']]


def ShardPath(out, k, kind):
    return os.path.join(out, f'{kind}_{k:05d}.{"npy" if kind == "emb" else "csv"}')


def Embed(args):
    os.makedirs(args.out, exist_ok=True)
    posts = Posts(args)
    shards = [posts.iloc[i:i + args.shard_size] for i in range(0, len(posts), args.shard_size)]
    todo = [k for k in range(len(shards)) if not os.path.exists(ShardPath(args.out, k, 'ids'))]
    log.info('постов %d, шардов %d, осталось %d', len(posts), len(shards), len(todo))
    if not todo:
        return

    start = time.time()
    tokenizer, model, device = encoder.Load()
    log.info('модель %s загружена за %.0f с, устройство %s', encoder.MODEL, time.time() - start, device)
    meta_path = os.path.join(args.out, 'meta.json')
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    meta.update(model=encoder.MODEL, dim=encoder.DIM, pooling='cls', normalized=True, dtype='float16',
                max_tokens=args.max_tokens, n_posts=len(posts), shard_size=args.shard_size,
                events=os.path.basename(args.events), limit=args.limit)

    t0, done, truncated = time.time(), 0, meta.get('truncated', 0)
    for k in todo:
        shard, t = shards[k], time.time()
        texts = shard.text.tolist()
        if k == 0:   # самые длинные посты — в первом шарде
            truncated = encoder.Truncated(texts, args.max_tokens)
            log.info('длиннее %d токенов (обрезаются): %d постов', args.max_tokens, truncated)
        vectors = encoder.Encode(texts, args.max_tokens, args.batch_tokens).astype(np.float16)
        tmp = ShardPath(args.out, k, 'emb') + '.tmp.npy'
        np.save(tmp, vectors)
        os.replace(tmp, ShardPath(args.out, k, 'emb'))
        # ids пишется последним: шард готов, только когда есть ids
        shard[['id']].rename(columns={'id': 'event_id'}).to_csv(ShardPath(args.out, k, 'ids') + '.tmp', index=False)
        os.replace(ShardPath(args.out, k, 'ids') + '.tmp', ShardPath(args.out, k, 'ids'))
        done += len(shard)
        rate = done / (time.time() - t0)
        left = sum(len(shards[j]) for j in todo) - done
        log.info('шард %d/%d: %d постов за %.0f с; %.0f постов/с, осталось ~%.0f мин',
                 k + 1, len(shards), len(shard), time.time() - t, rate, left / rate / 60)
    meta['truncated'] = truncated
    json.dump(meta, open(meta_path, 'w'), ensure_ascii=False, indent=1)
    log.info('готово за %.1f мин', (time.time() - t0) / 60)


def Merge(args):
    ids_files = sorted(glob.glob(os.path.join(args.out, 'ids_*.csv')))
    meta = json.load(open(os.path.join(args.out, 'meta.json')))
    expected = -(-meta['n_posts'] // meta['shard_size'])
    if len(ids_files) != expected:
        sys.exit(f'готово шардов {len(ids_files)} из {expected}: сначала досчитать embed')
    ids = pd.concat([pd.read_csv(f, dtype=str) for f in ids_files], ignore_index=True)
    if ids.event_id.duplicated().any() or len(ids) != meta['n_posts']:
        sys.exit(f'id: {len(ids)} строк, повторов {ids.event_id.duplicated().sum()}, ожидалось {meta["n_posts"]}')

    merged = os.path.join(args.out, 'merged')
    os.makedirs(merged, exist_ok=True)
    path = os.path.join(merged, 'embeddings.npy')
    matrix = np.lib.format.open_memmap(path + '.tmp.npy', mode='w+', dtype=np.float16, shape=(len(ids), meta['dim']))
    row = 0
    for f in ids_files:
        vectors = np.load(f.replace('ids_', 'emb_').replace('.csv', '.npy'))
        if len(vectors) != len(pd.read_csv(f, dtype=str)):
            sys.exit(f'{f}: число векторов и id не совпадает')
        matrix[row:row + len(vectors)] = vectors
        row += len(vectors)
    matrix.flush()
    norms = np.linalg.norm(np.asarray(matrix[::max(1, len(ids) // 100_000)], dtype=np.float32), axis=1)
    log.info('нормы (выборка): min %.4f, max %.4f, NaN %d', norms.min(), norms.max(), int(np.isnan(norms).sum()))
    del matrix
    os.replace(path + '.tmp.npy', path)
    ids.insert(0, 'row', range(len(ids)))
    ids.to_csv(os.path.join(merged, 'ids.csv'), index=False)
    log.info('merged: %d векторов, %.2f ГБ', len(ids), os.path.getsize(path) / 1e9)


def Main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    embed = sub.add_parser('embed', help='посчитать шарды')
    embed.add_argument('--events', default='data/events/final/events.csv.gz')
    embed.add_argument('--out', required=True, help='папка прогона: шарды, meta.json, merged/')
    embed.add_argument('--limit', type=int, default=0, help='только первые N постов (проверка); 0 = все')
    embed.add_argument('--shard-size', type=int, default=10_000)
    embed.add_argument('--max-tokens', type=int, default=encoder.MAX_TOKENS)
    embed.add_argument('--batch-tokens', type=int, default=encoder.BATCH_TOKENS)
    merge = sub.add_parser('merge', help='склеить шарды в merged/')
    merge.add_argument('--out', required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
    Embed(args) if args.command == 'embed' else Merge(args)


if __name__ == '__main__':
    Main()
