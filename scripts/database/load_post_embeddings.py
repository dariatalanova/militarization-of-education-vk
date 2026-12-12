"""Загрузка эмбеддингов текстов постов (bge-m3, rag_tool/text_search/embed_posts.py) в таблицу post_embeddings.

    python scripts/database/load_post_embeddings.py --emb merged/embeddings.npy --ids merged/ids.csv

Строка i файла ids.csv (event_id = id в events) соответствует строке i embeddings.npy. Загрузка кусками через
бинарный COPY, каждый кусок — отдельная транзакция: после обрыва повторный запуск продолжает с уже загруженного
числа строк. Нужна роль с правом записи (DB_USER), то есть подключение через SSH-туннель (DB_HOST=localhost).
Индекс HNSW и право чтения для app_reader — потом, на самом сервере: scripts/database/post_embeddings_index.sql.
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
from pgvector import HalfVector
from pgvector.psycopg import register_vector

from db import Connect

CHUNK = 50_000


def CreateTable(conn, dim):
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS post_embeddings (
            event_id text PRIMARY KEY,
            embedding halfvec({int(dim)}) NOT NULL
        )""")
    table_dim = conn.execute("SELECT atttypmod FROM pg_attribute "
                             "WHERE attrelid = 'post_embeddings'::regclass AND attname = 'embedding'").fetchone()[0]
    if table_dim != dim:
        sys.exit(f'В таблице post_embeddings размерность {table_dim}, в файле {dim}')
    conn.commit()


def Main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--emb', required=True, help='embeddings.npy, форма (n, 1024)')
    parser.add_argument('--ids', required=True, help='ids.csv (row, event_id), строки в том же порядке')
    parser.add_argument('--replace', action='store_true', help='очистить таблицу перед загрузкой')
    args = parser.parse_args()

    emb = np.load(args.emb, mmap_mode='r')
    ids = pd.read_csv(args.ids, dtype=str).event_id
    n, dim = emb.shape
    if len(ids) != n:
        sys.exit(f'Строк в ids.csv {len(ids):,}, векторов {n:,} — файлы не совпадают')
    print(f'{n:,} векторов размерности {dim}')

    with Connect() as conn:
        CreateTable(conn, dim)
        register_vector(conn)
        if args.replace:
            conn.execute('TRUNCATE post_embeddings')
            conn.commit()
        start = conn.execute('SELECT count(*) FROM post_embeddings').fetchone()[0]
        if start >= n:
            print('Всё уже загружено')
            return
        if start:
            print(f'Уже загружено {start:,} — продолжаю')
        missing = conn.execute('SELECT count(*) FROM unnest(%s::text[]) i WHERE NOT EXISTS '
                               '(SELECT 1 FROM events e WHERE e.id = i)', [ids.sample(min(n, 1000), random_state=0).tolist()]).fetchone()[0]
        if missing:
            print(f'Внимание: {missing} из 1000 случайных event_id нет в events')

        t0 = time.time()
        for offset in range(start, n, CHUNK):
            vectors = np.asarray(emb[offset:offset + CHUNK], dtype=np.float16)
            with conn.cursor() as cur, cur.copy('COPY post_embeddings (event_id, embedding) FROM STDIN WITH (FORMAT binary)') as copy:
                copy.set_types(['text', 'halfvec'])
                for event_id, vector in zip(ids.iloc[offset:offset + CHUNK], vectors):
                    copy.write_row((event_id, HalfVector(vector)))
            conn.commit()
            done = min(offset + CHUNK, n)
            rate = (done - start) / (time.time() - t0)
            print(f'{done:,} / {n:,}  ({rate:,.0f} строк/с, осталось ~{(n - done) / rate / 60:.0f} мин)', flush=True)


if __name__ == '__main__':
    Main()
