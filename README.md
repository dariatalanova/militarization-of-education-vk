# Militarization of Education in Russia

Detecting and exploring war-related events in Russian educational institutions through VK social network data.

In December 2022, Russian law (270-FZ) required all state institutions — including schools, kindergartens, colleges and universities — to maintain official VK accounts. This made VK a valuable archive for social research, as educational institutions regularly report on their activities there.

The project collected 102.8M posts from 67.7k accounts of educational institutions (January 2022 – June 2026) and identified 992k reports from 50.5k schools, kindergartens, colleges and universities about events related to the war in Ukraine held with pupils taking part (`data/events/final/`). On top of this dataset, the thesis builds a retrieval-augmented tool for researchers and journalists ([`rag_tool/docs`](rag_tool/docs/thesis_proposal.pdf)).

## Repository structure

The folders follow the path of the data: collection → database → filtering → LLM labelling → final dataset, and then the projects built on it.

```
├── data/            not in git; description in data/README.md
├── collection/      data collection
│   ├── vk/              VK API: groups, posts, photos
│   ├── sites/           institutions' websites: type, INN, staff, documents
│   └── procurement/     public procurement contracts of schools
├── database/        PostgreSQL: loading posts, the final dataset and embeddings
├── filtering/       keyword filter and deduplication
├── llm_labelling/   LLM: event filter and event formats
├── dataset/         matching publics with organizations → the final dataset
├── rag_tool/        thesis: the RAG tool (SQL, text and photo search, Experiments 1–3), interface, proposals
│   └── photo_search/   photo search with CLIP: Experiment 3, also the ML course project
└── letters/         letters to soldiers: reading children's letters from photos with a VLM, emotions, landing page
```

| Part | Status |
|---|---|
| Data collection, filtering and labelling (`collection/` … `dataset/`) | done |
| RAG tool (`rag_tool/`): SQL and text retrieval, thesis Experiments 1–2 | planned, see [`rag_tool/README.md`](rag_tool/README.md) |
| Photo search (`rag_tool/photo_search/`): Experiment 3, ML course project | in progress, see [`rag_tool/photo_search/README.md`](rag_tool/photo_search/README.md) |
| Letters to soldiers (`letters/`) | in progress, see [`letters/README.md`](letters/README.md) |

## Data pipeline

```
VK API → PostgreSQL → keyword filtering → deduplication → LLM: event filter → LLM: event format
                                                                                      ↓
                    institutions' websites → matching publics with organizations → account filtering
                                                                                      ↓
                                               final dataset: data/events/final/ (build_final_events.py)
```

### 1. Data collection (`collection/`)

**VK (`collection/vk/`)**
- `get_cities.py` — list of cities to scope the search
- `get_groups.py` — VK group ids of educational institutions by city
- `get_groups_info.py` — metadata for each group (location, description)
- `get_posts.py` — all posts of the collected groups
- `get_sites.py` — website links of the groups
- `get_photos.py` — photos of the final event posts: `links` collects photo URLs, `download` saves the images

All group ids are in `data/reference/id_groups.csv`.

**Institutions' websites (`collection/sites/`).** Institution type, INN and staff from official websites:
- `get_gosweb.py` — sites on the Gosuslugi (gosweb) platform
- `get_mskobr.py` — Moscow schools (mskobr.ru)
- `get_tatar.py` — Tatarstan schools (edu.tatar.ru)
- `get_sveden.py` — other sites, section «Сведения об образовательной организации» (`/sveden/`)
- `get_documents.py` — catalogue of documents on school websites (links only): curriculum, academic calendar, timetables, menus, exams, methodological recommendations, etc., with document type and school year → `data/sites/documents/school_documents.csv.gz`. Sites that do not open directly are retried through a Russian proxy (`PROXY_URL` in `.env`)
- `night_run.sh` — overnight run of `get_sveden.py`

**Procurement (`collection/procurement/`)**
- `get_contracts.py` — public procurement contracts of schools by INN, 2022–2023, from the Clearspending API: `fetch` (resumable; shared rate limit of 1 request/s, the API answers 429 and stops responding when queried faster), `build` → `data/procurement/contracts_2022-2023.csv.gz` (one row per contract) and `products_2022-2023.csv.gz` (one row per item, with OKPD2 code)

### 2. Database (`database/`)
Connection parameters come from `.env` (`DB_*`); environment variables override it (e.g. `DB_HOST=localhost` behind an SSH tunnel). The main role is accepted only through an SSH tunnel; from outside the server accepts only the read-only role `app_reader` over SSL (`APP_DB_*` in `.env`, `DB_SSLMODE=require`).
- `db.py` — shared connection (`Connect()`); `python database/db.py` checks the server: version, rights, pgvector, tables, memory settings
- `load_final.py` — loads the final dataset into tables `events` (with `category_ids smallint[]`) and `event_publics` (institution type, region; `owner_id = -id` for joins) via COPY; `--replace` reloads, `--publics-only` replaces only `event_publics` (e.g. after region fixes)
- `load_embeddings.py` — `load`: CLIP photo embeddings (`embeddings.npy` + row-aligned `photos.csv`) into table `photos` (`halfvec`, binary COPY in resumable chunks; needs pgvector ≥ 0.7 on the server); `index`: B-tree on `event_id` and HNSW (cosine) index, built after loading
- `load_post_embeddings.py` — bge-m3 embeddings of post texts (`merged/embeddings.npy` + `ids.csv` from `rag_tool/text_search/embed_posts.py`) into table `post_embeddings` (`halfvec(1024)`, binary COPY in resumable chunks); `post_embeddings_index.sql` — HNSW (cosine) index and read access for `app_reader`, run on the server
- `load_photo_urls.py` — VK links of the photos (`url_604`, `url`, size) from `data/photos/photos.csv` into table `photo_urls` (one row per `photo_id` of `photos`; a separate table so that `photos` and its HNSW index are not rewritten)
- `build_posts_meta.sql` — before dropping the raw table `posts` (102M posts, 90 GB; raw data archived on Google Drive): `posts_keywords` (full texts of posts matching the war lexicon of `filtering_keywords.py`, the LLM candidates), `posts_meta` (one row per post without text: date, text length, number of hashtags, keyword flag), `hashtags_monthly` (public × month × hashtag → posts), `posts_monthly` (public × month → all posts, keyword posts, events: the denominator for shares); runs on the server, ~1.5 h (102,831,244 posts; 2,364,571 keyword posts; 41.3M public × month × hashtag rows). `posts_meta_indexes.sql` — their indexes, built after `posts` was dropped (2026-11-29). Per-post hashtag lists and the texts of non-keyword posts are kept only in the raw archive
- `dash_views.sql` — schema `dash` for Experiment 1: views `publics`, `events`, `posts_monthly`, `formats` with only the data shown in the interface (kept publics, occupied regions except Crimea left out), read access for `app_reader`; the SQL written by the LLM runs with `search_path = dash`. Run on the server with the main role
- `insert_posts.py`, `insert_groups.py` — load posts and publics into PostgreSQL

### 3. Filtering (`filtering/`)
- `filtering_keywords.py` — selects posts with a war-related lexicon (Russian inflected forms) and joins public metadata

- `deduplication.ipynb` — removes near-identical posts published on the same day (TF-IDF cosine similarity)

### 4. LLM labelling (`llm_labelling/`)
- `llm.ipynb` (Google Colab, Qwen2.5-Instruct)
  - event filter: keeps posts that report a specific event held by the institution, linked to the war, with pupils taking part (91.8% accuracy, F1 93.8% on 427 hand-labelled posts) → `llm_filter_*.csv`
  - event format: assigns one or more of eight formats → `llm_topics_*.csv` (cleaned into the final dataset by `dataset/build_final_events.py`)
- `evaluate_categories.py` — compares the event formats with 500 hand-labelled posts (exact match 72.0%, micro F1 81.6%)

### 5. Final dataset (`dataset/`)
Matching publics with organizations and building the final dataset:
- `build_reference.py` — reference table of publics: names, sites, INN
- `merge_orgs.py` — merges VK groups with organizations
- `get_orgs.py` — organization data from DaData by INN / name
- `export_final.py` — final institutions table: type of each public (school, kindergarten, association, college, university, other = music and sports schools, additional education, non-educational)
- `get_city_regions.py` — region of the VK city from the VK API (`database.getCities`) for publics whose region is not known otherwise → `data/vk/city_regions.csv`, used by `build_final_events.py` (the remaining publics got a region by hand from their name, description and site: `data/orgs/region_by_name.csv`)
- `build_final_events.py` — **the final dataset**: event posts from `llm_topics_*.csv` of schools, kindergartens, their associations, colleges and universities (music and sports schools, other additional education and non-educational accounts dropped), with institution type and region, duplicates removed, event formats re-parsed → `data/events/final/`

## Letters to soldiers (`letters/`)

Children's letters to soldiers read from the photos of school posts with a VLM, the emotions children name in them, and a landing page; also the emotions schools ascribe to children in posts of formats 1–2 (`letters/posts_emotions/`). See [`letters/README.md`](letters/README.md).

## Requirements

- Python 3.11, packages in `requirements.txt`
- `.env` (template: `.env.example`) with VK API tokens (`TOKEN_*`), PostgreSQL credentials (`DB_*`) and `DADATA_TOKEN`
- GPU for the LLM steps (run on Google Colab with A100)
