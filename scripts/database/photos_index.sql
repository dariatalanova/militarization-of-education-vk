-- Индексы таблицы photos (эмбеддинги фото, halfvec(1024), ~4,58 млн строк).
-- Запускать на самом сервере БД, ПОСЛЕ окончания загрузки photos (load_embeddings.py load),
-- чтобы обрыв клиентского соединения не прервал CREATE INDEX:
--   nohup sudo -u postgres psql -d <база> -f photos_index.sql > photos_index.log 2>&1 &
-- Прогресс (в другой сессии psql):
--   SELECT phase, tuples_done, tuples_total, now() - a.query_start AS elapsed
--   FROM pg_stat_progress_create_index p JOIN pg_stat_activity a USING (pid);
--
-- На сервере 7,6 GB RAM без swap. Граф HNSW (~11–12 GB) не помещается в 4 GB: после ~1,4 млн строк
-- pgvector напишет NOTICE "hnsw graph no longer fits into maintenance_work_mem" и продолжит
-- строить с диска, заметно медленнее. Параллельные воркеры выключены: при параллельной сборке
-- граф лежит в разделяемой памяти (/dev/shm, по умолчанию половина RAM ≈ 3,8 GB), и сборка
-- с 4 GB упала бы с ошибкой "could not resize shared memory segment".

\set ON_ERROR_STOP on
\timing on
SET client_min_messages = notice;
SET statement_timeout = 0;
SET maintenance_work_mem = '4GB';
SET max_parallel_maintenance_workers = 0;

-- B-tree для связи с events (минуты)
CREATE INDEX IF NOT EXISTS photos_event_id ON photos (event_id);

-- HNSW по косинусному расстоянию (параметры по умолчанию pgvector)
CREATE INDEX IF NOT EXISTS photos_embedding_hnsw ON photos
    USING hnsw (embedding halfvec_cosine_ops) WITH (m = 16, ef_construction = 64);

ANALYZE photos;

-- Запасной вариант, если HNSW строится слишком долго (по прогрессу выше осталось больше суток):
-- отменить сборку (SELECT pg_cancel_backend(<pid>)) и построить IVFFlat. Он строится за часы, мало
-- памяти требует; lists ≈ sqrt(4,58 млн). При поиске: SET ivfflat.probes = 40;
--   CREATE INDEX photos_embedding_ivfflat ON photos
--       USING ivfflat (embedding halfvec_cosine_ops) WITH (lists = 2000);
