"""Загрузка CLIP-эмбеддингов фотографий в PostgreSQL (pgvector, тип halfvec) и построение индексов.

    python scripts/database/load_embeddings.py load --emb merged/embeddings.npy --photos merged/photos.csv
    python scripts/database/load_embeddings.py index --mem 4GB --workers 4

Строка i файла photos.csv соответствует строке i embeddings.npy. В photos.csv нужен photo_id и либо event_id,
либо owner_id + post_id (event_id = owner_id_post_id, как id в events); photo_n, url, url_604 берутся, если есть.

Загрузка идёт кусками через бинарный COPY, каждый кусок — отдельная транзакция: после обрыва повторный
запуск `load` продолжает с уже загруженного числа строк. Индексы (HNSW по embedding, B-tree по event_id)
строятся отдельной командой `index` после загрузки; на ~4.6M векторов это часы.
На сервере 7,6 GB RAM без swap, поэтому --mem по умолчанию 4GB: граф HNSW (~10 GB) туда не поместится,
pgvector не упадёт, а достроит индекс медленнее, с диска.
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
OPTIONAL = ['photo_n', 'url', 'url_604']
TYPES = {'photo_id': 'text', 'event_id': 'text', 'photo_n': 'int2', 'url': 'text', 'url_604': 'text',
         'embedding': 'halfvec'}


def CreateTable(conn, dim):
    # CREATE EXTENSION обычно требует суперпользователя; если расширение уже включено — ничего не делает
    conn.execute('CREATE EXTENSION IF NOT EXISTS vector')
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS photos (
            photo_id text PRIMARY KEY,
            event_id text NOT NULL,
            photo_n smallint,
            url text,
            url_604 text,
            embedding halfvec({int(dim)}) NOT NULL
        )""")
    table_dim = conn.execute("SELECT atttypmod FROM pg_attribute "
                             "WHERE attrelid = 'photos'::regclass AND attname = 'embedding'").fetchone()[0]
    if table_dim != dim:
        sys.exit(f'В таблице photos размерность {table_dim}, в файле {dim}')
    conn.commit()


def Columns(path):
    header = set(pd.read_csv(path, nrows=0).columns)
    if 'photo_id' not in header:
        sys.exit('В photos.csv нет столбца photo_id')
    if 'event_id' in header:
        source = ['event_id']
    elif {'owner_id', 'post_id'} <= header:
        source = ['owner_id', 'post_id']
    else:
        sys.exit('В photos.csv нужен event_id или owner_id + post_id')
    optional = [c for c in OPTIONAL if c in header]
    return ['photo_id'] + source + optional, ['photo_id', 'event_id'] + optional


def Rows(chunk, columns):
    if 'event_id' not in chunk:
        chunk['event_id'] = chunk['owner_id'] + '_' + chunk['post_id']
    if 'photo_n' in chunk:
        chunk['photo_n'] = pd.to_numeric(chunk['photo_n']).astype('Int16')
    frame = chunk[columns].astype(object)
    return frame.where(frame.notna(), None).itertuples(index=False, name=None)


def Load(args):
    emb = np.load(args.emb, mmap_mode='r')
    n, dim = emb.shape
    usecols, columns = Columns(args.photos)
    n_rows = sum(len(c) for c in pd.read_csv(args.photos, usecols=['photo_id'], chunksize=1_000_000))
    if n_rows != n:
        sys.exit(f'Строк в photos.csv {n_rows:,}, векторов {n:,} — файлы не совпадают')
    print(f'{n:,} векторов размерности {dim}, {emb.dtype}; столбцы: {", ".join(columns)}')

    with Connect() as conn:
        CreateTable(conn, dim)
        register_vector(conn)
        if args.replace:
            conn.execute('TRUNCATE photos')
            conn.commit()
        start = conn.execute('SELECT count(*) FROM photos').fetchone()[0]
        if start >= n:
            print('Всё уже загружено')
            return
        if start:
            print(f'Уже загружено {start:,} — продолжаю')

        copy_sql = f'COPY photos ({", ".join(columns + ["embedding"])}) FROM STDIN WITH (FORMAT binary)'
        reader = pd.read_csv(args.photos, usecols=usecols, dtype=str, chunksize=CHUNK,
                             skiprows=lambda i: 0 < i <= start)
        offset, t0 = start, time.time()
        for chunk in reader:
            vectors = np.asarray(emb[offset:offset + len(chunk)], dtype=np.float16)
            with conn.cursor() as cur, cur.copy(copy_sql) as copy:
                copy.set_types([TYPES[c] for c in columns + ['embedding']])
                for row, vector in zip(Rows(chunk, columns), vectors):
                    copy.write_row((*row, HalfVector(vector)))
            conn.commit()
            offset += len(chunk)
            rate = (offset - start) / (time.time() - t0)
            print(f'{offset:,} / {n:,}  ({rate:,.0f} строк/с, осталось ~{(n - offset) / rate / 60:.0f} мин)', flush=True)


def Index(args):
    with Connect(autocommit=True) as conn:
        conn.execute("SELECT set_config('maintenance_work_mem', %s, false)", [args.mem])
        conn.execute("SELECT set_config('max_parallel_maintenance_workers', %s, false)", [str(args.workers)])
        conn.execute('SET statement_timeout = 0')
        for name, sql in [
            ('event_id', 'CREATE INDEX IF NOT EXISTS photos_event_id ON photos (event_id)'),
            ('HNSW', f'CREATE INDEX IF NOT EXISTS photos_embedding_hnsw ON photos '
                     f'USING hnsw (embedding halfvec_cosine_ops) WITH (m = {int(args.m)}, ef_construction = {int(args.ef)})'),
        ]:
            t0 = time.time()
            print(f'Индекс {name}…', flush=True)
            conn.execute(sql)
            print(f'  готово за {(time.time() - t0) / 60:.1f} мин')
        conn.execute('ANALYZE photos')


def Main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    load = sub.add_parser('load', help='загрузить векторы')
    load.add_argument('--emb', required=True, help='embeddings.npy, форма (n, dim)')
    load.add_argument('--photos', required=True, help='photos.csv, строки в том же порядке')
    load.add_argument('--replace', action='store_true', help='очистить таблицу photos перед загрузкой')
    index = sub.add_parser('index', help='построить индексы после загрузки')
    index.add_argument('--mem', default='4GB', help='maintenance_work_mem (не больше свободной RAM сервера)')
    index.add_argument('--workers', type=int, default=4, help='max_parallel_maintenance_workers')
    index.add_argument('--m', type=int, default=16)
    index.add_argument('--ef', type=int, default=64, help='ef_construction')
    args = parser.parse_args()
    Load(args) if args.command == 'load' else Index(args)


if __name__ == '__main__':
    Main()
