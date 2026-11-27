# CLAUDE.md

Context for Claude Code sessions on this project. Read `README.md`, `data/README.md` and the README of the part you work on before changing anything.

## Project

Master's thesis: a retrieval-augmented tool for researchers and journalists that answers questions about war propaganda in Russian educational institutions, based on the reports these institutions publish on VK (proposal: `docs/thesis_proposal.pdf`).

- `scripts/` — data pipeline (done): VK scraping → PostgreSQL → keyword filter → deduplication → LLM event filter and format classifier → matching publics with organizations via their websites.
- `rag_tool/` — the thesis tool (planned). A router sends each question to SQL (Experiment 1), text retrieval (Experiment 2) or photo search (Experiment 3).
- `rag_tool/photo_search/` — Experiment 3, also the Machine Learning course project (`docs/ml_project_proposal.pdf`): CLIP photo search with Russian queries, approaches A (baseline), B (LLM rewrites the query into English visual descriptions), C (B + VLM re-ranking). **Current focus.**

## Working with the user

- The user writes in Russian: answer in Russian. READMEs, CLAUDE.md and documentation are in English. Code comments are in Russian, as in the existing scripts.
- Commit or push only when the user asks.
- Keep the structure clean: every new script goes into the matching thematic folder (never the repo root or `scripts/` root); when adding scripts or data, update the README of that part and `data/README.md`.
- Prefer concise, explained results; when reporting metrics, give the numbers, not just "good".

## Data

`data/` is **not in git** (large files and personal data); only `data/README.md` and `data/reference/` are tracked. On a new machine the data must be copied separately. For photo search you need:

- `data/events/final/events.csv.gz` + `publics.csv` — **the final dataset**: 992k war-related event posts of schools, kindergartens, their associations, colleges and universities (~340 MB; music/sports schools and other non-general accounts dropped), and their publics with institution type and region (built by `scripts/merging/build_final_events.py` from the raw LLM output `data/events/topics/llm_topics_1..18.csv`). Column `category_ids` = event formats 1–8. Photos of dropped publics are still in `photos.csv`: filter by the post ids of `events.csv.gz`.
- `data/photos/photos.csv` — ~4.66M photos of these posts with VK URLs (~2.7 GB); `data/photos/posts_status.csv`. Images are not downloaded; `scripts/scraping-vk/get_photos.py download --dest PATH` downloads them.

Layout: `reference/`, `vk/`, `sites/{raw,info,people,documents}`, `orgs/`, `events/{final,topics,keywords,emotions,archive}`, `annotation/`, `photos/`, `logs/` — see `data/README.md`.

## Privacy rules (the repository is public)

- Never commit anything from `data/` except `data/README.md` and `data/reference/`.
- Never publish names of school staff (`data/sites/people/`) or any table derived from them.
- Do not commit notebook outputs that contain post texts; clear outputs before committing.
- Faces must be blurred when photos are shown in the tool.
- Secrets live only in `.env` (see `.env.example`); never print them or put them in code.

## Environment

- Python 3.11, `requirements.txt`. GPU steps (LLM classification, CLIP and VLM) run on a GPU machine or Google Colab.
- LLM used in the pipeline: Qwen2.5-32B-Instruct, 4-bit.
- PostgreSQL with pgvector (remote server; credentials in `.env`, `DB_*`): raw tables `posts`, `publics`; final dataset `events`, `event_publics` (`scripts/database/load_final.py`); photo embeddings `photos` (`halfvec`, HNSW; `scripts/database/load_embeddings.py`). Some networks block port 5432: use another network or an SSH tunnel.

## Key facts

- LLM event filter: 91.8% accuracy, F1 93.8%, κ 0.82 on 427 hand-labelled posts.
- LLM format classifier on 500 hand-labelled posts (`data/annotation/categories_manual.csv`, script `scripts/llm/evaluate_categories.py`): exact match 72.0%, micro F1 81.6%; format 1 (gifts for soldiers) F1 91.8%, format 2 (camouflage nets, trench candles) F1 90.9%.
- Institution type rules: colleges and universities are kept as separate types (`колледж`, `вуз`); only activity schools (music, sport, languages, etc.), additional education and non-educational accounts are excluded from the final dataset.
