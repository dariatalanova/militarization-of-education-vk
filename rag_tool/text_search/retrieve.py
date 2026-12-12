"""Поиск постов по вопросу (эксперимент 2, подход A — baseline): вопрос кодируется bge-m3 (encoder.py) как есть,
в таблице post_embeddings ищутся ближайшие посты (косинусное расстояние, HNSW-индекс post_embeddings_hnsw), к ним
подтягиваются текст и дата (events) и паблик (event_publics). Общий код для интерфейса, оценки и подходов B (HyDE)
и C (проверка кандидатов), которые будут добавлены сюда же.

    from retrieve import SearchPosts
    posts = SearchPosts('что школы отправляют на фронт', filters=Filters(date_from='2025-01-01'), limit=20)

    .venv/bin/python rag_tool/text_search/retrieve.py "что школы отправляют на фронт" -k 10 --from 2025-01-01

Фильтры — те же, что у поиска фото (класс Filters из photo_search/search/search.py): период, тип учреждения, регион,
формат. Применяются при обходе индекса (hnsw.iterative_scan); если фильтр узкий и обход упирается в
hnsw.max_scan_tuples, поиск повторяется точным перебором по отфильтрованным постам.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from pgvector import HalfVector
from pgvector.psycopg import register_vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'database'))
sys.path.insert(0, str(ROOT / 'rag_tool' / 'photo_search' / 'search'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from db import Connect  # noqa: E402
from search import Filters  # noqa: E402

EF_SEARCH = 200
MAX_SCAN_TUPLES = 40000
COLUMNS = ['event_id', 'similarity', 'owner_id', 'post_id', 'post_date', 'category_ids', 'public_name',
           'institution_type', 'region', 'post_url', 'post_text']


def NearestSql(conditions, exact):
    # hnsw: ORDER BY по расстоянию через индекс, фильтр — EXISTS на каждый найденный пост.
    # exact: сначала все подходящие посты, расстояние для каждого («+ 0» не даёт взять HNSW-индекс)
    where = ' AND '.join(conditions)
    if not exact:
        exists = (f'WHERE EXISTS (SELECT 1 FROM events e JOIN event_publics ep ON ep.owner_id = e.owner_id '
                  f'WHERE e.id = pe.event_id AND {where})') if conditions else ''
        return f"""
            SELECT pe.event_id, pe.embedding <=> %(q)s AS distance
            FROM post_embeddings pe {exists}
            ORDER BY pe.embedding <=> %(q)s LIMIT %(limit)s"""
    return f"""
        SELECT pe.event_id, pe.embedding <=> %(q)s AS distance
        FROM (SELECT e.id FROM events e JOIN event_publics ep ON ep.owner_id = e.owner_id WHERE {where}) ev
        JOIN post_embeddings pe ON pe.event_id = ev.id
        ORDER BY (pe.embedding <=> %(q)s) + 0 LIMIT %(limit)s"""


def RunSearch(conn, vector, filters, limit, exact):
    conditions, params = filters.Sql()
    params.update(q=HalfVector(vector), limit=limit)
    sql = f"""
        WITH nearest AS MATERIALIZED ({NearestSql(conditions, exact)})
        SELECT n.event_id, 1 - n.distance AS similarity, e.owner_id, e.post_id, e.post_date, e.category_ids,
               ep.public_name, ep.institution_type, ep.region,
               'https://vk.com/wall' || e.owner_id || '_' || e.post_id AS post_url, e.post_text
        FROM nearest n
        JOIN events e ON e.id = n.event_id
        JOIN event_publics ep ON ep.owner_id = e.owner_id
        ORDER BY n.distance"""
    with conn.transaction():
        conn.execute(f'SET LOCAL hnsw.ef_search = {EF_SEARCH}')
        if (conditions or limit > EF_SEARCH) and not exact:
            conn.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
            conn.execute(f'SET LOCAL hnsw.max_scan_tuples = {MAX_SCAN_TUPLES}')
        rows = conn.execute(sql, params).fetchall()
    return pd.DataFrame(rows, columns=COLUMNS)


def SearchPosts(query=None, vector=None, filters=None, limit=20, conn=None):
    """Ближайшие к вопросу посты: DataFrame (COLUMNS) по убыванию similarity, не больше limit строк.

    query — текст вопроса или vector — готовый вектор (например, среднее гипотетических постов HyDE).
    В attrs: mode (hnsw / exact), times (encode, search), query.
    """
    filters = filters or Filters()
    times = {'encode': 0.0}
    if vector is None:
        from encoder import Encode
        start = time.time()
        vector = Encode([query])[0]
        times['encode'] = time.time() - start

    own = conn is None
    conn = conn or Connect()
    try:
        register_vector(conn)
        start = time.time()
        posts, mode = RunSearch(conn, vector, filters, limit, False), 'hnsw'
        if len(posts) < limit and filters.Sql()[0]:
            posts, mode = RunSearch(conn, vector, filters, limit, True), 'exact'
        times['search'] = time.time() - start
    finally:
        if own:
            conn.close()
    posts.attrs.update(mode=mode, times=times, query=query)
    return posts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('query')
    parser.add_argument('-k', type=int, default=10, help='число постов')
    parser.add_argument('--from', dest='date_from')
    parser.add_argument('--to', dest='date_to')
    parser.add_argument('--type', dest='types', action='append', default=[], help='тип учреждения (можно несколько)')
    parser.add_argument('--region', dest='regions', action='append', default=[])
    parser.add_argument('--format', dest='formats', action='append', type=int, default=[])
    args = parser.parse_args()

    posts = SearchPosts(args.query, filters=Filters(args.date_from, args.date_to, args.types, args.regions,
                                                    args.formats), limit=args.k)
    t = posts.attrs['times']
    print(f'{len(posts)} постов; режим {posts.attrs["mode"]}; кодирование {t["encode"]:.2f} с, поиск {t["search"]:.2f} с')
    for row in posts.itertuples():
        text = ' '.join(row.post_text.split())[:160]
        print(f'{row.similarity:.3f}  {row.post_date}  {row.institution_type}, {row.region}\n       {text}')
