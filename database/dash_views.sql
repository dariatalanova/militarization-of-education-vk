-- Схема dash: то, что видит языковая модель в эксперименте 1 (rag_tool/sql/llm_sql.py), — только видимые в
-- интерфейсе данные: паблики итогового датасета (kept) без оккупированных частей Донецкой, Луганской, Запорожской
-- и Херсонской областей (HIDDEN_REGIONS в rag_tool/app/common.py; Крым и Севастополь остаются).
-- Запросы модели выполняются с search_path = dash, в транзакции только для чтения, ролью app_reader.
-- Выполнять основной ролью (владелец таблиц), повторный запуск безопасен:
--   psql -d vk_educational_institutions -f database/dash_views.sql
CREATE SCHEMA IF NOT EXISTS dash;

CREATE OR REPLACE VIEW dash.publics AS
SELECT owner_id, public_name, institution_type, region, city_name, n_posts AS n_events
FROM public.event_publics
WHERE kept AND coalesce(region, '') <> ALL (ARRAY['Донецкая Народная Республика', 'Луганская Народная Республика',
                                                 'Запорожская область', 'Херсонская область']);

CREATE OR REPLACE VIEW dash.events AS
SELECT e.id, e.owner_id, e.post_date, e.category_ids AS formats, e.post_text
FROM public.events e
WHERE e.owner_id IN (SELECT owner_id FROM dash.publics);

CREATE OR REPLACE VIEW dash.posts_monthly AS
SELECT pm.owner_id, pm.month, pm.n_posts, pm.n_events
FROM public.posts_monthly pm
WHERE pm.owner_id IN (SELECT owner_id FROM dash.publics);

CREATE OR REPLACE VIEW dash.formats AS
SELECT * FROM (VALUES
    (1, 'Подарки солдатам', 'Gifts for soldiers'),
    (2, 'Маскировочные сети, окопные свечи и другое', 'Camouflage nets, trench candles and more'),
    (3, 'Гумпомощь', 'Humanitarian aid'),
    (4, 'Встречи с участниками СВО', 'Meetings with war veterans'),
    (5, 'Музеи и выставки', 'Museums and exhibitions'),
    (6, 'Концерты', 'Concerts'),
    (7, 'Уроки и классные часы', 'Lessons and class hours'),
    (8, 'Другое', 'Other')
) AS f(format_id, name_ru, name_en);

GRANT USAGE ON SCHEMA dash TO app_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA dash TO app_reader;
