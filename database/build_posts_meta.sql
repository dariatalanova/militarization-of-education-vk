-- Метаданные всех постов перед удалением таблицы posts (102 млн постов, 90 GB; сырые данные — в архиве на Google Drive).
-- Сохраняется всё, что нужно для анализа без полного текста:
--   posts_keywords   — полные тексты постов, прошедших фильтр по военной лексике (те же выражения,
--                      что в filtering_keywords.py): кандидаты для LLM, включая непризнанные событиями
--   posts_meta       — одна строка на пост: паблик, пост, дата, длина текста, число хэштегов, флаг ключевых слов
--   hashtags_monthly — паблик × месяц × хэштег -> число постов
--   posts_monthly    — паблик × месяц -> все посты, посты с ключевыми словами, события (events)
-- Запуск на сервере БД (три полных прохода по posts, ~3–4 ч; регулярные выражения — ~5,5 тыс. постов/с на ядро):
--   nohup sudo -u postgres psql -d <база> -f build_posts_meta.sql > build_posts_meta.log 2>&1 &
-- posts принадлежит postgres, поэтому скрипт запускается от суперпользователя, а таблицы в конце передаются dasha.
-- Если скрипт упал после шагов 1–2, оставшееся запускается отдельно: шапка с SET + текст начиная с «-- 3.».
-- Проверки в конце; posts этот скрипт НЕ удаляет. Индексы posts_meta и hashtags_monthly (~6–7 GB) строятся после
-- удаления posts (posts_meta_indexes.sql): до этого на диске не хватает места.

\set ON_ERROR_STOP on
\timing on
SET statement_timeout = 0;
SET work_mem = '256MB';
SET max_parallel_workers_per_gather = 3;

-- 1. Тексты постов с военной лексикой: одно выражение-объединение 50 шаблонов, без учёта регистра
CREATE TABLE posts_keywords AS
SELECT id, owner_id, post_id, post_date, post_text
FROM posts
WHERE post_text <> '' AND post_text ~* (
    '(^|[^а-яёА-ЯЁ])сво([^а-яёА-ЯЁ]|$)' || '|' ||
    '(^|[^а-яёА-ЯЁa-zA-Z0-9])гум.{0,30}помощ' || '|' ||
    'специальн.{1,10}военн.{1,10}операц' || '|' ||
    'частичн.{1,30}мобилизац' || '|' ||
    'вагнер' || '|' ||
    'спецоперац' || '|' ||
    'маскировочн.{1,10}сет' || '|' ||
    'окопн.{1,10}свечи' || '|' ||
    'письм.{0,10}солдат' || '|' ||
    'письм.{0,10}военнослужащ' || '|' ||
    'наш.{0,5}бойц' || '|' ||
    'наш.{0,5}солдат' || '|' ||
    'наш.{0,5}военнослужащ' || '|' ||
    'наш.{0,5}воинов' || '|' ||
    'своих.{0,5}не.{0,5}бросаем' || '|' ||
    'посылк.{0,10}солдат' || '|' ||
    'открытк.{0,10}солдат' || '|' ||
    'посылк.{0,10}военнослужащ' || '|' ||
    'открытк.{0,10}военнослужащ' || '|' ||
    'для.{0,10}бойцов' || '|' ||
    'для.{0,10}солдат' || '|' ||
    'для.{0,10}воинов' || '|' ||
    'для.{0,10}военнослужащ' || '|' ||
    'ветеран.{0,5}боевых.{0,5}действий' || '|' ||
    'герои.{0,5}нашего.{0,5}времени' || '|' ||
    'время.{0,5}героев' || '|' ||
    'парт.{0,5}героя' || '|' ||
    'героисво' || '|' ||
    'тепло.{0,5}родного.{0,5}дома' || '|' ||
    'событи.{0,30}украин' || '|' ||
    'ветеран.{0,30}украин' || '|' ||
    'денацификац' || '|' ||
    'демилитаризац' || '|' ||
    '(^|[^а-яёА-ЯЁ])гум.{0,30}груз' || '|' ||
    'талисман.{0,10}добра' || '|' ||
    'добрые.{0,10}письма' || '|' ||
    'военн.{0,10}действ.{0,10}украин' || '|' ||
    'поддерж.{0,30}военнослуж' || '|' ||
    'поддерж.{0,30}солдат' || '|' ||
    'поддерж.{0,30}бойцов' || '|' ||
    'поддерж.{0,30}воинов' || '|' ||
    'знание.{0,3}герои' || '|' ||
    'подар.{0,10}солдат' || '|' ||
    'фронтовая.{0,5}открытка' || '|' ||
    'нашим.{0,5}героям' || '|' ||
    'армейск.{0,5}душ' || '|' ||
    'открыт.{0,50}мемориальн.{0,10}доск' || '|' ||
    'блиндажн.{0,10}свеч' || '|' ||
    'лица героев' || '|' ||
    'zдай.{0,5}бумагу');
ALTER TABLE posts_keywords ADD PRIMARY KEY (id);
CREATE INDEX posts_keywords_owner_date ON posts_keywords (owner_id, post_date);

-- 2. Метаданные всех постов (без текста)
CREATE TABLE posts_meta AS
SELECT p.owner_id, p.post_id, p.post_date,
       length(p.post_text) AS text_len,
       (SELECT count(*) FROM regexp_matches(p.post_text, '#[[:alnum:]_]+', 'g'))::smallint AS n_hashtags,
       (k.id IS NOT NULL) AS has_keywords
FROM posts p LEFT JOIN posts_keywords k ON k.id = p.id;

-- 3. Хэштеги по пабликам и месяцам (нижний регистр, без «#»; хэштег считается один раз на пост —
--    дубли убираются внутри поста). Только посты с «#» (~40 млн из 102 млн). Сортировка запрещена: планировщик
--    выбирал сортировку всех постов вместе с текстами (~80 GB временных файлов) и переполнил диск; вместо неё —
--    хэш-агрегация в одном процессе: до 2 GB памяти (work_mem × hash_mem_multiplier), остальное — на диск, ~1 ч.
--    Memoize отключён: он кэширует тексты постов (бесполезно, они почти не повторяются) и берёт ещё столько же
--    памяти — с work_mem 2GB процесс занял 7,2 GB и был убит OOM (на сервере 7,7 GB)
SET max_parallel_workers_per_gather = 0;
SET work_mem = '1GB';
SET enable_sort = off;
SET enable_incremental_sort = off;
SET enable_memoize = off;
CREATE TABLE hashtags_monthly AS
SELECT p.owner_id, date_trunc('month', p.post_date)::date AS month, t.tag, count(*)::int AS n_posts
FROM posts p
CROSS JOIN LATERAL (SELECT DISTINCT lower(m[1]) AS tag
                    FROM regexp_matches(p.post_text, '#([[:alnum:]_]+)', 'g') AS m) t
WHERE p.post_text LIKE '%#%'
GROUP BY 1, 2, 3;
RESET max_parallel_workers_per_gather;
RESET enable_sort;
RESET enable_incremental_sort;
RESET enable_memoize;
SET work_mem = '256MB';

-- 4. Активность пабликов по месяцам: знаменатель для долей событий
CREATE TABLE posts_monthly AS
SELECT m.owner_id, m.month, m.n_posts, m.n_keywords, coalesce(e.n_events, 0) AS n_events, m.avg_text_len
FROM (SELECT owner_id, date_trunc('month', post_date)::date AS month, count(*)::int AS n_posts,
             count(*) FILTER (WHERE has_keywords)::int AS n_keywords, round(avg(text_len))::int AS avg_text_len
      FROM posts_meta GROUP BY 1, 2) m
LEFT JOIN (SELECT owner_id, date_trunc('month', post_date)::date AS month, count(*)::int AS n_events
           FROM events GROUP BY 1, 2) e USING (owner_id, month);
ALTER TABLE posts_monthly ADD PRIMARY KEY (owner_id, month);

ALTER TABLE posts_keywords OWNER TO dasha;
ALTER TABLE posts_meta OWNER TO dasha;
ALTER TABLE hashtags_monthly OWNER TO dasha;
ALTER TABLE posts_monthly OWNER TO dasha;

ANALYZE posts_keywords;
ANALYZE posts_meta;
ANALYZE hashtags_monthly;
ANALYZE posts_monthly;

-- Проверки: все посты учтены; события — подмножество постов с ключевыми словами
SELECT (SELECT count(*) FROM posts) AS posts,
       (SELECT count(*) FROM posts_meta) AS posts_meta,
       (SELECT sum(n_posts) FROM posts_monthly) AS posts_monthly_sum,
       (SELECT count(*) FROM posts_keywords) AS posts_keywords;
SELECT count(*) AS events_total,
       count(*) FILTER (WHERE k.id IS NOT NULL) AS events_in_posts_keywords,
       count(*) FILTER (WHERE m.post_id IS NOT NULL) AS events_in_posts_meta
FROM events e
LEFT JOIN posts_keywords k ON k.id = e.id
LEFT JOIN posts_meta m ON m.owner_id = e.owner_id AND m.post_id = e.post_id;
SELECT relname, pg_size_pretty(pg_total_relation_size(oid)) AS size
FROM pg_class WHERE relname IN ('posts_keywords', 'posts_meta', 'hashtags_monthly', 'posts_monthly') ORDER BY 1;
