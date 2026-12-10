"""Подключение к PostgreSQL по параметрам DB_* из .env (корень проекта) или из переменных окружения.

Переменные окружения важнее .env: например, при SSH-туннеле достаточно `export DB_HOST=localhost`.

    python scripts/database/db.py    # проверка сервера: версия, права, pgvector, таблицы, настройки памяти
"""
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / '.env')


def Connect(**kwargs):
    # keepalives — чтобы долгие COPY и построение индекса не обрывались на простое сети
    return psycopg.connect(
        host=os.environ['DB_HOST'],
        port=os.environ.get('DB_PORT', '5432'),
        dbname=os.environ['DB_NAME'],
        user=os.environ['DB_USER'],
        password=os.environ['DB_PASSWORD'],
        # извне сервер пускает только роль на чтение и только по SSL (DB_SSLMODE=require)
        sslmode=os.environ.get('DB_SSLMODE', 'prefer'),
        connect_timeout=15,
        keepalives=1,
        keepalives_idle=60,
        **kwargs,
    )


CHECKS = [
    ('Версия', 'SELECT version()'),
    ('Пользователь, суперпользователь', 'SELECT current_user, rolsuper FROM pg_roles WHERE rolname = current_user'),
    ('Право CREATE в базе', 'SELECT has_database_privilege(current_database(), \'CREATE\')'),
    ('pgvector (доступен / установлен)',
     "SELECT default_version, installed_version FROM pg_available_extensions WHERE name = 'vector'"),
    ('Размер базы', 'SELECT pg_size_pretty(pg_database_size(current_database()))'),
    ('maintenance_work_mem', 'SHOW maintenance_work_mem'),
    ('max_parallel_maintenance_workers', 'SHOW max_parallel_maintenance_workers'),
    ('shared_buffers', 'SHOW shared_buffers'),
]

TABLES = """
SELECT c.relname, c.reltuples::bigint, pg_size_pretty(pg_total_relation_size(c.oid))
FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE c.relkind = 'r' AND n.nspname = 'public' ORDER BY 1
"""


def Check():
    with Connect() as conn:
        for title, query in CHECKS:
            print(f'{title}: {conn.execute(query).fetchone()}')
        print('Таблицы (примерное число строк, размер):')
        for name, rows, size in conn.execute(TABLES):
            print(f'  {name}: {rows:,} строк, {size}')


if __name__ == '__main__':
    Check()
