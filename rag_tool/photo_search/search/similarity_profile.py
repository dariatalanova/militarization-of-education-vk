"""Профиль сходства выдачи: как падает сходство лучшего фото поста с номером поста. По нему выбран порог SIM_MIN
(search.py): посты, у которых лучшее фото ниже порога, интерфейс не показывает.

Для каждого запроса и подхода — сходство на 1, 10, 30, 60, 100, 200-м посте и сколько постов не ниже SIM_MIN.
Тестовые запросы (--sanity) показывают, где кончаются хорошие совпадения; запросы без подходящих фото (--null:
жираф, суши, серфер...) — насколько высоко поднимается сходство, когда искать нечего.

    python rag_tool/photo_search/search/similarity_profile.py --sanity --approach A B
    python rag_tool/photo_search/search/similarity_profile.py --null --approach A B
"""
import argparse
import csv
from pathlib import Path

from search import SIM_MIN, SearchPhotos

QUERIES = Path(__file__).resolve().parents[1] / 'queries'
RANKS = [1, 10, 30, 60, 100, 200]


def Read(name):
    with open(QUERIES / name, encoding='utf-8') as f:
        return [row['query'] for row in csv.DictReader(f)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('queries', nargs='*')
    parser.add_argument('--sanity', action='store_true', help='тестовые запросы (sanity_queries.csv)')
    parser.add_argument('--null', action='store_true', help='запросы без подходящих фото (null_queries.csv)')
    parser.add_argument('--approach', nargs='+', default=['A'])
    parser.add_argument('--limit', type=int, default=300, help='фото до отбора лучшего фото поста')
    args = parser.parse_args()
    queries = list(args.queries) + (Read('sanity_queries.csv') if args.sanity else []) \
        + (Read('null_queries.csv') if args.null else [])

    print('запрос | подход | постов | сходство на постах ' + ' '.join(map(str, RANKS))
          + ' | постов не ниже порога | время', flush=True)
    for query in queries:
        for approach in args.approach:
            posts = SearchPhotos(query, approach=approach, limit=args.limit, best_per_post=True)
            sim = posts.similarity.tolist()
            t = posts.attrs['times']
            print(f'{query} | {approach} | {len(posts)} | '
                  + ' '.join(f'{sim[r - 1]:.3f}' for r in RANKS if r <= len(sim)) + ' | '
                  + f'{sum(v >= SIM_MIN[approach] for v in sim)} (≥ {SIM_MIN[approach]}) | '
                  + ', '.join(f'{k} {v:.1f}' for k, v in t.items()), flush=True)
