-- Индексы posts_meta (102 млн строк, ~5–6 GB) и hashtags_monthly. Строить ПОСЛЕ удаления posts:
-- до этого на диске не хватает места.
--   nohup sudo -u postgres psql -d <база> -f posts_meta_indexes.sql > posts_meta_indexes.log 2>&1 &
\set ON_ERROR_STOP on
\timing on
SET statement_timeout = 0;
SET maintenance_work_mem = '2GB';
ALTER TABLE posts_meta ADD PRIMARY KEY (owner_id, post_id);
CREATE INDEX IF NOT EXISTS posts_meta_date ON posts_meta (post_date);
CREATE INDEX IF NOT EXISTS hashtags_monthly_tag ON hashtags_monthly (tag, month);
CREATE INDEX IF NOT EXISTS hashtags_monthly_owner ON hashtags_monthly (owner_id, month);
ANALYZE posts_meta;
SELECT pg_size_pretty(pg_total_relation_size('posts_meta')) AS posts_meta_size,
       pg_size_pretty(pg_total_relation_size('hashtags_monthly')) AS hashtags_monthly_size;
