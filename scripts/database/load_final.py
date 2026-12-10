"""Загрузка итогового датасета (data/events/final) в PostgreSQL через COPY.

Таблицы:
  events         — посты-события (events.csv.gz); category_ids — массив форматов 1–8
  event_publics  — паблики с типом учреждения и регионом (publics.csv); owner_id = -id, для join с events

    python scripts/database/load_final.py              # таблицы должны быть пустыми
    python scripts/database/load_final.py --replace    # очистить и загрузить заново
    python scripts/database/load_final.py --publics-only   # заново только event_publics (например, после правки регионов)
"""
import argparse
import sys

import pandas as pd

from db import Connect, ROOT

FINAL = ROOT / 'data' / 'events' / 'final'
CHUNK = 100_000

TABLES = """
CREATE TABLE IF NOT EXISTS event_publics (
    id bigint PRIMARY KEY,
    owner_id bigint GENERATED ALWAYS AS (-id) STORED,
    public_name text,
    public_description text,
    city_id integer,
    city_name text,
    n_posts integer,
    institution_type text,
    inn text,
    site text,
    type_source text,
    region text,
    region_source text,
    kept boolean
);
CREATE TABLE IF NOT EXISTS events (
    id text PRIMARY KEY,
    owner_id bigint NOT NULL,
    post_id bigint NOT NULL,
    post_date date,
    post_text text,
    category_ids smallint[],
    llm_response_topic text
);
"""

# вторичные индексы строятся после загрузки — так быстрее
INDEXES = """
CREATE UNIQUE INDEX IF NOT EXISTS event_publics_owner_id ON event_publics (owner_id);
CREATE INDEX IF NOT EXISTS event_publics_type ON event_publics (institution_type);
CREATE INDEX IF NOT EXISTS event_publics_region ON event_publics (region);
CREATE INDEX IF NOT EXISTS events_owner_id ON events (owner_id);
CREATE INDEX IF NOT EXISTS events_post_date ON events (post_date);
CREATE INDEX IF NOT EXISTS events_category_ids ON events USING gin (category_ids);
ANALYZE event_publics;
ANALYZE events;
"""

PUBLIC_COLUMNS = ['id', 'public_name', 'public_description', 'city_id', 'city_name', 'n_posts', 'institution_type',
                  'inn', 'site', 'type_source', 'region', 'region_source', 'kept']
EVENT_COLUMNS = ['id', 'owner_id', 'post_id', 'post_date', 'post_text', 'category_ids', 'llm_response_topic']


def CopyFrames(conn, table, columns, frames):
    # пустая ячейка без кавычек в CSV = NULL
    n = 0
    with conn.cursor() as cur, cur.copy(f'COPY {table} ({", ".join(columns)}) FROM STDIN WITH (FORMAT csv)') as copy:
        for frame in frames:
            copy.write(frame[columns].to_csv(index=False, header=False))
            n += len(frame)
            print(f'  {table}: {n:,}', end='\r', flush=True)
    print(f'  {table}: {n:,} строк')


def Events(path):
    for chunk in pd.read_csv(path, dtype=str, chunksize=CHUNK):
        # "1,7" -> "{1,7}" (литерал массива PostgreSQL)
        chunk['category_ids'] = '{' + chunk['category_ids'] + '}'
        yield chunk


def Main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--events', default=FINAL / 'events.csv.gz')
    parser.add_argument('--publics', default=FINAL / 'publics.csv')
    parser.add_argument('--replace', action='store_true', help='очистить таблицы перед загрузкой')
    parser.add_argument('--publics-only', action='store_true', help='заменить только event_publics, посты не трогать')
    args = parser.parse_args()

    with Connect() as conn:
        conn.execute(TABLES)
        if args.publics_only:
            # одной транзакцией: интерфейс до COMMIT видит старую таблицу
            conn.execute('TRUNCATE event_publics')
            CopyFrames(conn, 'event_publics', PUBLIC_COLUMNS, [pd.read_csv(args.publics, dtype=str)])
            conn.execute('ANALYZE event_publics')
            return
        for table in ('events', 'event_publics'):
            if args.replace:
                conn.execute(f'TRUNCATE {table}')
            elif conn.execute(f'SELECT EXISTS (SELECT 1 FROM {table})').fetchone()[0]:
                sys.exit(f'Таблица {table} не пуста; для перезагрузки запустите с --replace')

        CopyFrames(conn, 'event_publics', PUBLIC_COLUMNS, [pd.read_csv(args.publics, dtype=str)])
        CopyFrames(conn, 'events', EVENT_COLUMNS, Events(args.events))
        print('Индексы…')
        conn.execute(INDEXES)
    # выход из with = COMMIT: всё загружается одной транзакцией


if __name__ == '__main__':
    Main()
