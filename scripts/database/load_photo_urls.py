"""Ссылки на фото (VK) в таблицу photo_urls: photo_id -> url_604, url, width, height.

В таблице photos (эмбеддинги) ссылок нет; поиск по фото берёт их отсюда (JOIN по photo_id).
Отдельная таблица, а не колонки в photos: обновление строк photos переписало бы их и записи в HNSW-индексе.

    python scripts/database/load_photo_urls.py [--replace]

Источник — data/photos/photos.csv (~4,66 млн фото, ~2,9 GB). CSV читается потоком и грузится через COPY во
временную таблицу; в photo_urls попадают только фото, которые есть в photos (одна строка на photo_id).
С Mac — через SSH-туннель (порт 5432 закрыт в некоторых сетях), сжатие туннеля (-C) ускоряет загрузку ссылок:
    ssh -f -N -C -L 5434:localhost:5432 root@<сервер>;  DB_HOST=localhost DB_PORT=5434 python ...
"""
import sys
import csv
import time
import argparse

from db import Connect, ROOT

PHOTOS_CSV = ROOT / 'data' / 'photos' / 'photos.csv'
COLUMNS = ['photo_id', 'url_604', 'url', 'width', 'height']


def Int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def Load(replace=False):
    with Connect() as conn:
        exists = conn.execute("SELECT to_regclass('photo_urls') IS NOT NULL").fetchone()[0]
        if exists and not replace:
            n = conn.execute('SELECT count(*) FROM photo_urls').fetchone()[0]
            sys.exit(f'photo_urls уже есть ({n:,} строк); --replace — загрузить заново')

        conn.execute('DROP TABLE IF EXISTS photo_urls_staging')
        conn.execute('CREATE UNLOGGED TABLE photo_urls_staging '
                     '(photo_id text, url_604 text, url text, width int, height int)')
        start, n = time.time(), 0
        with open(PHOTOS_CSV, newline='', encoding='utf-8') as f, \
                conn.cursor().copy(f'COPY photo_urls_staging ({", ".join(COLUMNS)}) FROM STDIN') as copy:
            for row in csv.DictReader(f):
                if not row.get('photo_id'):
                    continue
                copy.write_row((row['photo_id'], row.get('url_604') or None, row.get('url') or None,
                                Int(row.get('width')), Int(row.get('height'))))
                n += 1
                if n % 500_000 == 0:
                    print(f'  {n:,} строк, {time.time() - start:.0f} с', flush=True)
        print(f'Загружено во временную таблицу: {n:,} строк за {time.time() - start:.0f} с', flush=True)

        # только фото из photos, по одной строке на photo_id (предпочтительно с url_604)
        conn.execute('DROP TABLE IF EXISTS photo_urls')
        conn.execute("""
            CREATE TABLE photo_urls AS
            SELECT DISTINCT ON (s.photo_id) s.photo_id, s.url_604, s.url, s.width, s.height
            FROM photo_urls_staging s
            WHERE EXISTS (SELECT 1 FROM photos p WHERE p.photo_id = s.photo_id)
            ORDER BY s.photo_id, (s.url_604 IS NULL)""")
        conn.execute('ALTER TABLE photo_urls ADD PRIMARY KEY (photo_id)')
        conn.execute('DROP TABLE photo_urls_staging')
        conn.execute('ANALYZE photo_urls')
        stats = conn.execute("""
            SELECT (SELECT count(*) FROM photo_urls), (SELECT count(*) FROM photos),
                   (SELECT count(*) FROM photo_urls WHERE url_604 IS NULL AND url IS NULL),
                   pg_size_pretty(pg_total_relation_size('photo_urls'))""").fetchone()
        print(f'photo_urls: {stats[0]:,} фото из {stats[1]:,} в photos; без ссылки: {stats[2]:,}; '
              f'размер {stats[3]}; всего {time.time() - start:.0f} с')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--replace', action='store_true', help='пересоздать photo_urls')
    Load(parser.parse_args().replace)
