"""Поиск фото по текстовому запросу: общий код для интерфейса (rag_tool/app) и оценки (evaluate.py).

Подход A (базовый): русский запрос кодируется текстовой частью MetaCLIP 2 как есть (text_encoder.py), в таблице
photos ищутся ближайшие векторы фото (косинусное расстояние, HNSW-индекс photos_embedding_hnsw), к фото
подтягиваются ссылка (photo_urls), пост (events) и паблик (event_publics).
Подход B: языковая модель переписывает запрос в описания фото по-русски и по-английски (rewrite.py), вектор
запроса — среднее векторов описаний; дальше поиск тот же.

    from search import Filters, SearchPhotos, GroupByPost
    photos = SearchPhotos('дети плетут маскировочные сети', filters=Filters(regions=['Свердловская область']))
    posts = GroupByPost(photos, posts=20, per_post=3)

    .venv/bin/python rag_tool/photo_search/search/search.py "окопные свечи" --from 2023-01-01 --type школа -k 10
    .venv/bin/python rag_tool/photo_search/search/search.py "окопные свечи" --approach B   # нужна Ollama (LLM_URL)

Фильтры (период, тип учреждения, регион, формат события) применяются внутри поиска по индексу: pgvector 0.8
продолжает обход графа, пока не наберёт нужное число подходящих фото (hnsw.iterative_scan). Если фильтр очень
узкий и обход упирается в предел (hnsw.max_scan_tuples), поиск повторяется точным перебором по отфильтрованным
постам — их тогда немного. Режим (hnsw / exact) и время пишутся в photos.attrs.

Фото детей: в интерфейсе показывать только с размытыми лицами.
"""
import sys
import time
import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from pgvector import HalfVector
from pgvector.psycopg import register_vector

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'database'))
from db import Connect  # noqa: E402

EF_SEARCH = 200          # ширина обхода графа HNSW: больше — точнее и медленнее
MAX_SCAN_TUPLES = 40000  # предел обхода при фильтрах, после него — точный перебор
COLUMNS = ['photo_id', 'event_id', 'photo_n', 'similarity', 'url', 'owner_id', 'post_id', 'post_date',
           'category_ids', 'public_name', 'institution_type', 'region', 'post_url', 'post_text']


@dataclass
class Filters:
    date_from: str | None = None                                # 'YYYY-MM-DD', включительно
    date_to: str | None = None                                  # 'YYYY-MM-DD', включительно
    institution_types: list[str] = field(default_factory=list)  # event_publics.institution_type
    regions: list[str] = field(default_factory=list)            # event_publics.region
    formats: list[int] = field(default_factory=list)            # форматы 1–8: хотя бы один из (events.category_ids)
    exclude_regions: list[str] = field(default_factory=list)    # регионы, которые не показывать (интерфейс)
    text_like: list[str] = field(default_factory=list)          # шаблоны ILIKE по тексту поста (дашборд по вопросу)
    text_any: bool = False                                      # шаблоны через OR (иначе — все сразу, AND)

    def Sql(self):
        # условия на events e и event_publics ep и их параметры
        conditions, params = [], {}
        if self.date_from:
            conditions.append('e.post_date >= %(date_from)s')
            params['date_from'] = self.date_from
        if self.date_to:
            conditions.append('e.post_date <= %(date_to)s')
            params['date_to'] = self.date_to
        if self.institution_types:
            conditions.append('ep.institution_type = ANY(%(types)s)')
            params['types'] = list(self.institution_types)
        if self.regions:
            conditions.append('ep.region = ANY(%(regions)s)')
            params['regions'] = list(self.regions)
        if self.formats:
            conditions.append('e.category_ids && %(formats)s::smallint[]')
            params['formats'] = [int(f) for f in self.formats]
        if self.text_like:
            conditions.append(f"e.post_text ILIKE {'ANY' if self.text_any else 'ALL'}(%(text_like)s)")
            params['text_like'] = list(self.text_like)
        if self.exclude_regions:
            # паблики без региона остаются
            conditions.append('coalesce(ep.region, \'\') <> ALL(%(exclude_regions)s)')
            params['exclude_regions'] = list(self.exclude_regions)
        return conditions, params


# порог сходства для показа: ниже — совпадение слишком слабое. Свой для каждого подхода, потому что у B (среднее
# нескольких описаний) сходства в целом ниже. Подобран similarity_profile.py 30.11.2026 на 14 тестовых запросах
# (на 200-м посте сходство не ниже 0,267 у A и 0,244 у B) и 6 запросах без подходящих фото (жираф, суши, серфер...:
# лучшее фото 0,17–0,24 у A, кроме пингвинов 0,27 — в школах бывают поделки с пингвинами; 0,14–0,24 у B).
# Сравнение с фоном (z относительно случайных фото) не подошло: у запросов без подходящих фото z не ниже.
SIM_MIN = {'A': 0.25, 'B': 0.24}


def QueryVector(query, approach='A', times=None):
    """Запрос -> (вектор 1024 float32 L2-нормированный, описания подхода B или None).

    A: запрос кодируется как есть. B: модель переписывает его в описания фото по-русски и по-английски
    (rewrite.py), их векторы усредняются и нормируются.
    """
    from text_encoder import Encode
    times = times if times is not None else {}
    if approach == 'A':
        start = time.time()
        vector = Encode([query])[0]
        times['encode'] = time.time() - start
        return vector, None
    if approach == 'B':
        from rewrite import Rewrite, Texts
        start = time.time()
        rewrites = Rewrite(query)
        times['rewrite'] = time.time() - start
        start = time.time()
        mean = Encode(Texts(rewrites)).mean(axis=0)
        times['encode'] = time.time() - start
        return mean / np.linalg.norm(mean), rewrites
    raise ValueError(f'Подход {approach!r} пока не реализован (есть: A, B)')


def NearestSql(conditions, exact):
    # ближайшие фото с учётом фильтров. hnsw: ORDER BY по расстоянию идёт через индекс, фильтр — EXISTS на каждое
    # найденное фото. exact: сначала все подходящие посты, потом их фото по индексу photos_event_id; «+ 0» в
    # ORDER BY не даёт планировщику взять HNSW-индекс, поэтому расстояние считается для всех этих фото
    where = ' AND '.join(conditions)
    if not exact:
        exists = (f'WHERE EXISTS (SELECT 1 FROM events e JOIN event_publics ep ON ep.owner_id = e.owner_id '
                  f'WHERE e.id = p.event_id AND {where})') if conditions else ''
        return f"""
            SELECT p.photo_id, p.event_id, p.photo_n, p.embedding <=> %(q)s AS distance
            FROM photos p {exists}
            ORDER BY p.embedding <=> %(q)s LIMIT %(limit)s"""
    return f"""
        SELECT p.photo_id, p.event_id, p.photo_n, p.embedding <=> %(q)s AS distance
        FROM (SELECT e.id FROM events e JOIN event_publics ep ON ep.owner_id = e.owner_id WHERE {where}) ev
        JOIN photos p ON p.event_id = ev.id
        ORDER BY (p.embedding <=> %(q)s) + 0 LIMIT %(limit)s"""


def SearchSql(conditions, exact, best_per_post=False):
    # MATERIALIZED: сначала поиск ближайших, потом подробности только для найденных фото.
    # best_per_post: от каждого поста только самое похожее фото (интерфейс показывает по одному фото на пост);
    # n_nearest — сколько фото нашёл поиск до этого отбора (по нему решается, нужен ли точный перебор)
    best = ('SELECT DISTINCT ON (event_id) * FROM nearest ORDER BY event_id, distance' if best_per_post
            else 'SELECT * FROM nearest')
    return f"""
        WITH nearest AS MATERIALIZED ({NearestSql(conditions, exact)}),
             nn AS MATERIALIZED ({best})
        SELECT nn.photo_id, nn.event_id, nn.photo_n, 1 - nn.distance AS similarity,
               coalesce(u.url_604, u.url) AS url, e.owner_id, e.post_id, e.post_date, e.category_ids,
               ep.public_name, ep.institution_type, ep.region,
               'https://vk.com/wall' || e.owner_id || '_' || e.post_id AS post_url, e.post_text,
               (SELECT count(*) FROM nearest) AS n_nearest
        FROM nn
        JOIN events e ON e.id = nn.event_id
        JOIN event_publics ep ON ep.owner_id = e.owner_id
        LEFT JOIN photo_urls u ON u.photo_id = nn.photo_id
        ORDER BY nn.distance"""


def RunSearch(conn, vector, filters, limit, exact, best_per_post=False):
    conditions, params = filters.Sql()
    params.update(q=HalfVector(vector), limit=limit)
    with conn.transaction():
        conn.execute(f'SET LOCAL hnsw.ef_search = {EF_SEARCH}')
        # без итеративного обхода HNSW отдаёт не больше ef_search фото, поэтому для больших limit он нужен и без фильтров
        if (conditions or limit > EF_SEARCH) and not exact:
            # relaxed_order: порядок почти точный, финальная сортировка — во внешнем запросе
            conn.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
            conn.execute(f'SET LOCAL hnsw.max_scan_tuples = {MAX_SCAN_TUPLES}')
        rows = conn.execute(SearchSql(conditions, exact, best_per_post), params).fetchall()
    photos = pd.DataFrame(rows, columns=COLUMNS + ['n_nearest'])
    n_nearest = int(photos.n_nearest.iloc[0]) if len(photos) else 0
    return photos.drop(columns='n_nearest'), n_nearest


def SearchPhotos(query=None, vector=None, approach='A', filters=None, limit=100, conn=None, best_per_post=False):
    """Ближайшие к запросу фото: DataFrame (COLUMNS), по убыванию similarity, не больше limit строк.

    query — текст запроса (кодируется по approach: A — как есть, B — через описания rewrite.py) или vector —
    готовый вектор запроса. В attrs: mode, times (rewrite, encode, search), query, approach, rewrites (B).
    best_per_post: от каждого поста только самое похожее фото. Слабые совпадения отсекает вызывающий: SIM_MIN.
    conn — открытое соединение (интерфейс держит одно); без него соединение открывается на один поиск.
    """
    filters = filters or Filters()
    times, rewrites = {'encode': 0.0}, None
    if vector is None:
        vector, rewrites = QueryVector(query, approach, times)

    own = conn is None
    conn = conn or Connect()
    try:
        register_vector(conn)
        start = time.time()
        (photos, n_nearest), mode = RunSearch(conn, vector, filters, limit, False, best_per_post), 'hnsw'
        # обход по индексу набрал меньше фото, чем нужно: фильтр узкий — точный перебор
        if n_nearest < limit and filters.Sql()[0]:
            (photos, n_nearest), mode = RunSearch(conn, vector, filters, limit, True, best_per_post), 'exact'
        times['search'] = time.time() - start
    finally:
        if own:
            conn.close()
    photos.attrs.update(mode=mode, times=times, query=query, approach=approach, rewrites=rewrites)
    return photos


def GroupByPost(photos, posts=20, per_post=3):
    """Фото -> посты: не больше per_post фото одного поста, первые posts постов по лучшему фото.

    Возвращает DataFrame по постам: поля поста, similarity лучшего фото, списки photo_ids, urls, similarities.
    """
    if photos.empty:
        return pd.DataFrame()
    top = photos.groupby('event_id', sort=False).head(per_post)
    post_cols = ['event_id', 'owner_id', 'post_id', 'post_date', 'category_ids', 'public_name',
                 'institution_type', 'region', 'post_url', 'post_text']
    grouped = (top.groupby('event_id', sort=False)
               .agg(similarity=('similarity', 'max'), photo_ids=('photo_id', list), urls=('url', list),
                    similarities=('similarity', list), n_found=('photo_id', 'size'))
               .reset_index())
    meta = top.drop_duplicates('event_id')[post_cols]
    result = grouped.merge(meta, on='event_id').sort_values('similarity', ascending=False).head(posts)
    return result.reset_index(drop=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('query')
    parser.add_argument('-k', type=int, default=20, help='число постов в выдаче')
    parser.add_argument('--per-post', type=int, default=3)
    parser.add_argument('--from', dest='date_from')
    parser.add_argument('--to', dest='date_to')
    parser.add_argument('--type', dest='types', action='append', default=[], help='тип учреждения (можно несколько)')
    parser.add_argument('--region', dest='regions', action='append', default=[])
    parser.add_argument('--format', dest='formats', action='append', type=int, default=[])
    parser.add_argument('--approach', choices=['A', 'B'], default='A')
    args = parser.parse_args()

    from rewrite import Texts
    filters = Filters(args.date_from, args.date_to, args.types, args.regions, args.formats)
    photos = SearchPhotos(args.query, approach=args.approach, filters=filters, limit=args.k * 5)
    posts = GroupByPost(photos, posts=args.k, per_post=args.per_post)
    t = photos.attrs['times']
    if photos.attrs['rewrites']:
        print(f'Описания ({t["rewrite"]:.1f} с):', *Texts(photos.attrs['rewrites']), sep='\n  - ')
    print(f'{len(photos)} фото, {len(posts)} постов; режим {photos.attrs["mode"]}; '
          f'кодирование {t["encode"]:.2f} с, поиск {t["search"]:.2f} с')
    if not posts.empty:
        view = posts[['similarity', 'n_found', 'post_date', 'category_ids', 'institution_type', 'region', 'post_url']]
        print(view.to_string(index=False, float_format='%.3f'))
