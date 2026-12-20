-- Индекс таблицы post_embeddings (эмбеддинги текстов постов bge-m3, halfvec(1024), ~992 тыс. строк) и право чтения
-- для интерфейса. Запускать на самом сервере БД после загрузки (load_post_embeddings.py), чтобы обрыв соединения
-- не прервал CREATE INDEX:
--   nohup sudo -u postgres psql -d <база> -f post_embeddings_index.sql > post_embeddings_index.log 2>&1 &
-- Прогресс (в другой сессии psql):
--   SELECT phase, tuples_done, tuples_total, now() - a.query_start AS elapsed
--   FROM pg_stat_progress_create_index p JOIN pg_stat_activity a USING (pid);
--
-- Граф HNSW на ~1 млн векторов — около 2,5 GB, помещается в maintenance_work_mem 4 GB (на сервере 7,6 GB RAM без
-- swap). Параллельные воркеры выключены по той же причине, что в photos_index.sql (/dev/shm ≈ 3,8 GB).

\set ON_ERROR_STOP on
\timing on
SET client_min_messages = notice;
SET statement_timeout = 0;
SET maintenance_work_mem = '4GB';
SET max_parallel_maintenance_workers = 0;

-- HNSW по косинусному расстоянию (параметры по умолчанию pgvector, как у photos)
CREATE INDEX IF NOT EXISTS post_embeddings_hnsw ON post_embeddings
    USING hnsw (embedding halfvec_cosine_ops) WITH (m = 16, ef_construction = 64);

ANALYZE post_embeddings;

-- интерфейс (Space) подключается ролью только для чтения
GRANT SELECT ON post_embeddings TO app_reader;
