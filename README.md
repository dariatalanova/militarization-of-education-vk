# Militarization of Education in Russia

Detecting and exploring war-related events in Russian educational institutions through VK social network data.

In December 2022, Russian law (270-FZ) required all state institutions — including schools, kindergartens, colleges and universities — to maintain official VK accounts. This made VK a valuable archive for social research, as educational institutions regularly report on their activities there.

The project collected 102.8M posts from 67.7k accounts of educational institutions (January 2022 – June 2026) and identified 992k reports from 50.5k schools, kindergartens, colleges and universities about events related to the war in Ukraine held with pupils taking part (`data/events/final/`). On top of this dataset, the thesis builds a retrieval-augmented tool for researchers and journalists ([`docs/thesis_proposal.pdf`](docs/thesis_proposal.pdf)).

## Repository structure

```
├── docs/            thesis and ML project proposals
├── data/            not in git; description in data/README.md
├── scripts/         data collection and filtering (pipeline below)
└── rag_tool/        thesis: the RAG tool (SQL, text and photo search, Experiments 1–3)
    └── photo_search/   photo search with CLIP: Experiment 3, also the ML course project
```

| Part | Status |
|---|---|
| Data collection and filtering (`scripts/`) | done |
| RAG tool (`rag_tool/`): SQL and text retrieval, thesis Experiments 1–2 | planned, see [`rag_tool/README.md`](rag_tool/README.md) |
| Photo search (`rag_tool/photo_search/`): Experiment 3, ML course project | in progress, see [`rag_tool/photo_search/README.md`](rag_tool/photo_search/README.md) |

## Data pipeline (`scripts/`)

```
VK API → PostgreSQL → keyword filtering → deduplication → LLM: event filter → LLM: event format
                                                                                      ↓
                    institutions' websites → matching publics with organizations → account filtering
                                                                                      ↓
                                               final dataset: data/events/final/ (build_final_events.py)
```

### 1. VK scraping (`scripts/scraping-vk/`)
- `get_cities.py` — list of cities to scope the search
- `get_groups.py` — VK group ids of educational institutions by city
- `get_groups_info.py` — metadata for each group (location, description)
- `get_posts.py` — all posts of the collected groups
- `get_sites.py` — website links of the groups
- `get_photos.py` — photos of the final event posts: `links` collects photo URLs, `download` saves the images

All group ids are in `data/reference/id_groups.csv`.

### 2. Database (`scripts/database/`)
Connection parameters come from `.env` (`DB_*`); environment variables override it (e.g. `DB_HOST=localhost` behind an SSH tunnel).
- `db.py` — shared connection (`Connect()`); `python scripts/database/db.py` checks the server: version, rights, pgvector, tables, memory settings
- `load_final.py` — loads the final dataset into tables `events` (with `category_ids smallint[]`) and `event_publics` (institution type, region; `owner_id = -id` for joins) via COPY; `--replace` reloads
- `load_embeddings.py` — `load`: CLIP photo embeddings (`embeddings.npy` + row-aligned `photos.csv`) into table `photos` (`halfvec`, binary COPY in resumable chunks; needs pgvector ≥ 0.7 on the server); `index`: B-tree on `event_id` and HNSW (cosine) index, built after loading
- `insert_posts.py`, `insert_groups.py` — load posts and publics into PostgreSQL
- `filtering_keywords.py` — selects posts with a war-related lexicon (Russian inflected forms) and joins public metadata

### 3. Deduplication (`scripts/deduplication/`)
- `deduplication.ipynb` — removes near-identical posts published on the same day (TF-IDF cosine similarity)

### 4. LLM classification (`scripts/llm/`)
- `llm.ipynb` (Google Colab, Qwen2.5-Instruct)
  - event filter: keeps posts that report a specific event held by the institution, linked to the war, with pupils taking part (91.8% accuracy, F1 93.8% on 427 hand-labelled posts) → `llm_filter_*.csv`
  - event format: assigns one or more of eight formats → `llm_topics_*.csv` (cleaned into the final dataset by `build_final_events.py`, step 6)
- `evaluate_categories.py` — compares the event formats with 500 hand-labelled posts (exact match 72.0%, micro F1 81.6%)
- `emotions.ipynb` (Google Colab, Qwen2.5-32B-Instruct) — children's emotions in posts of formats 1–2 (gifts and letters to soldiers; camouflage nets, trench candles) → `data/events/emotions/parts/`
- `parse_emotions.py` — parses the saved model answers into dictionary-form emotions, checks that each emotion occurs in the post, removes non-emotions (stop list) → `data/events/emotions/emotions_categories_1_2.csv`

### 5. Institutions' websites (`scripts/scraping-sites/`)
Institution type, INN and staff from official websites:
- `get_gosweb.py` — sites on the Gosuslugi (gosweb) platform
- `get_mskobr.py` — Moscow schools (mskobr.ru)
- `get_tatar.py` — Tatarstan schools (edu.tatar.ru)
- `get_sveden.py` — other sites, section «Сведения об образовательной организации» (`/sveden/`)
- `get_documents.py` — catalogue of documents on school websites (links only): curriculum, academic calendar, timetables, menus, exams, methodological recommendations, etc., with document type and school year → `data/sites/documents/school_documents.csv.gz`. Sites that do not open directly are retried through a Russian proxy (`PROXY_URL` in `.env`)
- `night_run.sh` — overnight run of `get_sveden.py`

### 6. Matching publics with organizations (`scripts/merging/`)
- `build_reference.py` — reference table of publics: names, sites, INN
- `merge_orgs.py` — merges VK groups with organizations
- `get_orgs.py` — organization data from DaData by INN / name
- `export_final.py` — final institutions table: type of each public (school, kindergarten, association, college, university, other = music and sports schools, additional education, non-educational)
- `build_final_events.py` — **the final dataset**: event posts from `llm_topics_*.csv` of schools, kindergartens, their associations, colleges and universities (music and sports schools, other additional education and non-educational accounts dropped), with institution type and region, duplicates removed, event formats re-parsed → `data/events/final/`

## Requirements

- Python 3.11, packages in `requirements.txt`
- `.env` (template: `.env.example`) with VK API tokens (`TOKEN_*`), PostgreSQL credentials (`DB_*`) and `DADATA_TOKEN`
- GPU for the LLM steps (run on Google Colab with A100)
