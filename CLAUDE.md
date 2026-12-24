# CLAUDE.md

Context for Claude Code sessions on this project. Read `README.md`, `data/README.md` and the README of the part you work on before changing anything.

## Project

Master's thesis: a retrieval-augmented tool for researchers and journalists that answers questions about war propaganda in Russian educational institutions, based on the reports these institutions publish on VK (proposal: `rag_tool/docs`).

The top-level folders follow the path of the data, then the projects built on the final dataset:

- Data pipeline (done): `collection/` (`vk/` VK scraping, `sites/` institutions' websites, `procurement/` procurement contracts of schools by INN) → `database/` (PostgreSQL loading) → `filtering/` (keyword filter, deduplication) → `llm_labelling/` (LLM event filter and format classifier) → `dataset/` (matching publics with organizations via their websites, the final dataset).
- `rag_tool/` — the thesis tool (router, Experiment 1 approaches 1 and 2, text retrieval A and answers with citations work; the test sets and approaches B, C of Experiment 2 are planned). `rag_tool/text_search/` — Experiment 2: bge-m3 post embeddings (`embed_posts.py`, Hábrók) and retrieval (`retrieve.py`). A router sends each question to SQL (Experiment 1), text retrieval (Experiment 2) or photo search (Experiment 3).
- `rag_tool/app/` — Streamlit interface (one tool: a question → `rag_tool/router.py` → numbers via SQL templates chosen by the LLM (`rag_tool/sql/templates.py`, fallback: SQL written by the LLM, `rag_tool/sql/llm_sql.py`; schema `dash` from `database/dash_views.sql`), an answer from posts with citations (`text_search/retrieve.py` + `rag_tool/answer.py`) or photos (A, B, C)), the base of the whole tool; runs locally via `rag_tool/app/run.sh`, Russian and English (strings in `rag_tool/app/i18n.py`). Also deployed to the public HF Space `daritalan/vk-schools` (CPU Upgrade with a 1 h sleep timer; `rag_tool/app/space/deploy.py`). Faces are blurred before a photo reaches the browser (`rag_tool/app/faces.py`); blurring misses some faces (~1%, see `rag_tool/app/README.md`); the user made the Space public on 2026-12-07, accepting this.
- `rag_tool/photo_search/` — Experiment 3, also the Machine Learning course project (`rag_tool/docs`): CLIP photo search with Russian queries, approaches A (baseline), B (LLM rewrites the query into English visual descriptions), C (B + VLM re-ranking). Since 2026-12-24 the interface uses only B (A as fallback when the model fails); C stays in code for experiments. **Current focus.**
- `letters/` — not part of the RAG tool: transcribing children's letters to soldiers from photos with a VLM (Hábrók), hand-checked by the user, and their emotions; `letters/posts_emotions/` — emotions ascribed to children in school posts of formats 1–2 (the parser is reused by `letters/emotions.py`); `letters/landing/` builds a static landing page about the letters (for the ML exam) into `data/letters/landing/`.

## Working with the user

- The user writes in Russian: answer in Russian. READMEs, CLAUDE.md and documentation are in English. Code comments are in Russian, as in the existing scripts.
- Commit or push only when the user asks.
- Keep the structure clean: every new script goes into the matching thematic folder (never the repo root); when adding scripts or data, update the README of that part and `data/README.md`.
- Prefer concise, explained results; when reporting metrics, give the numbers, not just "good".

## Data

`data/` is **not in git** (large files and personal data); only `data/README.md` and `data/reference/` are tracked. On a new machine the data must be copied separately. For photo search you need:

- `data/events/final/events.csv.gz` + `publics.csv` — **the final dataset**: 992k war-related event posts of schools, kindergartens, their associations, colleges and universities (~340 MB; music/sports schools and other non-general accounts dropped), and their publics with institution type and region (built by `dataset/build_final_events.py` from the raw LLM output `data/events/topics/llm_topics_1..18.csv`). Column `category_ids` = event formats 1–8. Photos of dropped publics are still in `photos.csv`: filter by the post ids of `events.csv.gz`.
- `data/photos/photos.csv` — ~4.66M photos of these posts with VK URLs (~2.7 GB); `data/photos/posts_status.csv`. Images are not downloaded; `collection/vk/get_photos.py download --dest PATH` downloads them.

Layout: `reference/`, `vk/`, `sites/{raw,info,people,documents}`, `orgs/`, `events/{final,topics,keywords,emotions,archive}`, `annotation/`, `photos/`, `embeddings/`, `models/`, `procurement/`, `logs/` — see `data/README.md`.

## Privacy rules (the repository is public)

- Never commit anything from `data/` except `data/README.md` and `data/reference/`.
- Never publish names of school staff (`data/sites/people/`) or any table derived from them.
- Do not commit notebook outputs that contain post texts; clear outputs before committing.
- Faces must be blurred when photos are shown in the tool.
- Secrets live only in `.env` (see `.env.example`); never print them or put them in code.

## Environment

- Python 3.11, `requirements.txt`. GPU steps (LLM classification, CLIP and VLM) run on a GPU machine or Google Colab.
- LLM used in the pipeline: Qwen2.5-32B-Instruct, 4-bit.
- LLM of the tool (router, SQL, answers): Qwen3-235B-A22B Instruct via the OpenRouter API (`LLM_API_KEY` in `.env`, key with a credit limit, since 2026-12-24); without a key `rag_tool/llm.py` falls back to `qwen3-vl:4b-instruct` in Ollama. Photo search B uses the same model (without a key the local Qwen3-VL-4B); C, evaluated with Qwen3-VL-235B-A22B via the API, is not in the interface (evaluation 2 of Experiment 3, `rag_tool/docs/evaluation_photo_search_api.csv`, mean 0–3: A 1.64, B 2.32, C 2.40; report `rag_tool/docs/report_photo_search.pdf`).
- PostgreSQL with pgvector (remote server; credentials in `.env`, `DB_*`): raw table `publics` (raw `posts` with full texts was dropped on 2026-11-29; raw data archived on Google Drive); post metadata `posts_meta`, `posts_keywords` (full texts of the 2.36M posts with war lexicon), `hashtags_monthly`, `posts_monthly` (`database/build_posts_meta.sql`); final dataset `events`, `event_publics` (`database/load_final.py`); photo embeddings `photos` (`halfvec`, HNSW; `database/load_embeddings.py`); photo links `photo_urls` (`database/load_photo_urls.py`); post text embeddings `post_embeddings` (bge-m3, `halfvec`, HNSW; `database/load_post_embeddings.py`; loaded and indexed 2026-12-20). Access (since 2026-11-30): the main role `DB_USER` connects only from the server itself, i.e. through an SSH tunnel (`DB_HOST=localhost`); from outside only the read-only role `app_reader` (`APP_DB_*`, SELECT on the interface tables) is allowed, and only over SSL (`DB_SSLMODE=require`). Hábrók jobs reach the main role through an SSH tunnel as server user `pgtunnel` (key `~/.ssh/id_db_tunnel` on Hábrók, port forwarding to localhost:5432 only; see `rag_tool/text_search/slurm/load_db.sh`).

## Key facts

- LLM event filter: 91.8% accuracy, F1 93.8%, κ 0.82 on 427 hand-labelled posts.
- LLM format classifier on 500 hand-labelled posts (`data/annotation/categories_manual.csv`, script `llm_labelling/evaluate_categories.py`): exact match 72.0%, micro F1 81.6%; format 1 (gifts for soldiers) F1 91.8%, format 2 (camouflage nets, trench candles) F1 90.9%.
- Institution type rules: colleges and universities are kept as separate types (`колледж`, `вуз`); only activity schools (music, sport, languages, etc.), additional education and non-educational accounts are excluded from the final dataset.
