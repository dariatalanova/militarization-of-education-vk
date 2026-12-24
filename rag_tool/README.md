# RAG tool

Question answering over reports of Russian educational institutions on war-related events: a retrieval-augmented tool for researchers and journalists. This is the thesis project. Proposal: [`docs`](docs/thesis_proposal.pdf).

The tool answers three kinds of requests:

- **quantitative** ("How many schools held war-related events in 2025?") are turned into SQL over the event table;
- **qualitative** ("How do teachers explain the reasons for the 'special military operation' to children?") are answered from the most relevant posts, with citations;
- **photo** queries are answered with CLIP search over the photos of the posts.

A router chooses one or more of these strategies for each question and extracts filters (year, institution type, region…). Photo search (Experiment 3) is also the Machine Learning course project and lives in [`photo_search/`](photo_search/README.md).

## Research question

Which architecture of a retrieval-augmented tool best answers questions about war propaganda in Russian educational institutions, based on the reports these institutions publish on VK?

### Language model

`llm.py` (2026-12-24): the router, both approaches of Experiment 1, the text answers to numbers and the answers from posts use **Qwen3-235B-A22B Instruct 2507** (open weights, `qwen/qwen3-235b-a22b-2507`) through the OpenRouter API (`LLM_API_KEY` in `.env` and as a Space secret; the key has a credit limit; only providers that do not keep requests for training, `data_collection: deny`, and that support a JSON schema of the answer). Without a key the same code calls `qwen3-vl:4b-instruct` in Ollama, which the tool used until 2026-12-24 (on the CPU of the Space: ~80 prompt tokens/s, 4,096-token context, so answers from posts took 25–55 s and saw only 350 characters per post; the small model also needed many guards in code). On the self-test questions the API model chose the right template in all 14 (the 4B model in 13 after three rounds of fixes), wrote answers from posts with concrete details and at most 3 citations per statement without trimming, and costs ~$0.0001–0.0003 per question about numbers and ~$0.001 per answer from posts (1,500 characters per post, ~6–12k prompt tokens; 6–20 s). Each call logs its cost (`cost`, US dollars). Photo search uses the API too (2026-12-24; evaluation 2: mean score 0–3 A 1.64, B 2.32, C 2.40): B rewrites queries with the same Qwen3-235B; C was evaluated with Qwen3-VL-235B-A22B Instruct and is not in the interface (see `photo_search/README.md`). Without a key everything falls back to the local Qwen3-VL-4B in Ollama, which the Space then starts; with a key it does not. The comparisons of the approaches in each experiment use one model for all approaches.

### Experiment 1: quantitative questions

Does a hybrid approach with SQL templates and an LLM fallback give more accurate answers than SQL written entirely by the LLM?

| Approach | What happens |
|---|---|
| 1. LLM-written SQL | The LLM writes the SQL from the question, the table description and a few example queries; the query runs read-only |
| 2. Templates with fallback | The LLM picks one of ten pre-written templates and fills in its parameters, code builds the SQL; if no template fits, the LLM writes the SQL as in approach 1 |

Metric: share of correct answers against reference numbers computed by direct SQL.

Approach 1 (`sql/llm_sql.py`, done 2026-12-20): the model (see Language model; developed with `qwen3-vl:4b-instruct` in Ollama; another one can be set in `SQL_MODEL`) gets the description of the tables with the definitions below, seven example questions with their SQL, and the question, and answers with JSON `{title, sql}` (empty `sql` = the data cannot answer). It sees only the schema `dash` (`database/dash_views.sql`): `publics`, `events` (`formats int[]`), `posts_monthly`, `formats`. The query is checked (one `SELECT`/`WITH` statement; no other schemas, system catalogs or functions such as `pg_*`, `set_config`, `dblink`) and runs as `app_reader` in a read-only transaction with `search_path = dash` and a 60 s limit; at most 1,000 rows. If the database returns an error, the model gets it and fixes the query, at most twice (a syntax error comes with a reminder of the clause order: the model put `JOIN` after `WHERE` when it combined a text search with formats, and one retry did not fix it, 2026-12-22). The prompt states the clause order too. In the tool, the region the router found in the question and matched to a database name is passed after the question ("Region in the database: X", the model filters with `p.region = 'X'`): on its own the model guessed regions by substring and missed (`ILIKE '%самара%'` found nothing for Самарская область: 0 instead of 3,109). For the evaluation both variants can be run (`--region`). Movements and other topics that are not a column (Юнармия, Движение первых…) are counted as events whose text mentions them (`post_text ILIKE '%юнарм%'`); every word that changes is cut to its stem (`'%движени% первых%'`: 48,850 posts; the phrase as written, `'%движение первых%'`, finds 11,346, because the most common form is «Движения первых»; a strict regular expression finds 48,254); without this rule the model compared `public_name = 'Юнармия'` and answered 0 (2026-12-22; 63,165 events mention Юнармия, 104 publics of Yunarmiya detachments have 1,819 events). Each answer is logged (`llm_sql {...}`: question, attempts, SQL, errors, time). In the interface a second call (`Explain`) turns the result (the whole table if it has up to 20 rows, otherwise a summary computed by code: totals, highest and lowest values, totals by year) into a short text answer in the interface language; it also sees the SQL, so that it says what was counted ("posts mentioning Юнармия", not "held by Юнармия"); when the SQL searches post texts, code adds an explicit note about it (`Mentions`), because the rule alone did not stop the model from writing "Движение первых провело" (the answer has no chart of its own: the dashboard with the question's filters is shown below it); it is not part of the SQL evaluation. `python rag_tool/sql/llm_sql.py "question"` (needs Ollama), `--selftest` runs ten questions; in the Space the variable `SQL_SELFTEST=1` writes them to the logs.

Approach 2 (`sql/templates.py`, done 2026-12-23; used in the interface, approach 1 is its fallback): the model does not write SQL. One call (`Pick`) gets the question and the list of templates and answers with JSON: the template and its parameters (time unit, what to rank by, number of rows, order, names to search in post texts, regions to compare). The filters of the question (period, region, institution types, formats) are taken from the router, the same filters the dashboard under the answer uses, so the answer and the dashboard give the same total. Code builds the query (`Build`) over the schema `dash` and runs it like approach 1 (checked, read-only, `app_reader`); only checked values go into it: regions and types from the database, formats as numbers, search words as letters, digits, spaces and hyphens. Names are searched with every word cut to its stem by code (`Stem`: an ending of vowels, й, ь is removed if at least 4 letters remain; `Pattern`: «Движение первых» → `'%движен% первых%'`, 48,860 posts), so the model cannot write the phrase as it is in the question. Code also guards the names: a name without Cyrillic letters or made only of general words (`GENERIC`: СВО, солдат, посылки, уроки…, words that are in almost every post or that a format covers) is dropped (the model searched '%сво%' in a question about meetings with war participants, and translated "gifts for soldiers" into «посылки солдатам», finding 0), and a known name found in the question (`KNOWN`: Юнармия, Движение первых, Орлята России, Бессмертный полк, Парта героя…) is added if the model left it out (it did once with Юнармия, and the answer gave the number of all events). A ranking without a number in the question gets 20 rows. If the model answers `none`, or the template query fails, approach 1 answers (`Answer.approach` = 1, logged as `sql_template {... "fallback": true}`).

| Template | Returns | Example question |
|---|---|---|
| `total` | number of events and of institutions | How many events did kindergartens hold in 2023? How many universities wrote about letters to soldiers? |
| `by_time` | events per year, month or day | In which year were there the most meetings with war participants? |
| `share` | events, all posts and the share of events: overall, per year or per month (the denominator is all posts of the same publics; formats and text search apply only to the numerator) | What share of university posts was about the war in 2024? |
| `by_region` | events and institutions per region; ranked by events, institutions or events per 10,000 minors (computed by code from `app/map/minors.csv`: the population is not in the database); named regions can be compared | Which regions have the most events per child? Татарстан or Башкирия? |
| `by_city` | events and institutions per city | Which cities of Tatarstan held the most? |
| `by_type` | events and institutions per institution type | Which type of institution held more? |
| `by_type_time` | events per institution type and year or month | Compare schools and colleges by year |
| `by_format` | events per format (a post can have several formats) | Of which formats were the events of Движение первых? |
| `by_format_time` | events per format and year or month | How did formats change over time? |
| `top_publics` | institutions (public name, type, region) with the most events | Which colleges held the most lessons of courage? |

`python rag_tool/sql/templates.py "question"` runs the router, the template (or the fallback) and the text answer (needs the API key or Ollama), `--selftest` runs thirteen questions; in the Space `SQL_SELFTEST=1` runs this self-test. Each choice is logged (`sql_template {...}`: question, template, parameters, time).

Definitions (decided 2026-12-20), used both in the reference SQL and in the table description for the LLM:

- **An institution is a public** (VK account), not an organization: INN is missing for 7% of school publics, 54% of kindergarten publics and almost all colleges and universities, so counting by INN would lose them.
- **Institution types are counted as they are in `event_publics.institution_type`**: `школа`, `детсад`, `школа_детсад`, `объединение при школе`, `объединение при детсаде`, `колледж`, `вуз`. Associations at a school are a type of their own and are not counted as schools.
- **An event is a post** in `events`: near-identical posts were removed during deduplication, so one post is one event.
- **Occupied regions of Ukraine except Crimea are left out** (Донецкая and Луганская «народные республики», Запорожская and Херсонская области), as in the interface (`HIDDEN_REGIONS` in `app/common.py`); Crimea and Sevastopol stay.
- Data cover 4 January 2022 – 22 June 2026. 537 events have no format (`category_ids` empty); 90 kept publics (850 events) have no region (2,491 before regions from VK cities and from the names of publics were added on 2026-12-20).

### Experiment 2: qualitative questions

Which better bridges the gap between users' questions and the language of the posts: rewriting the query with HyDE or verifying the retrieved candidates with an LLM?

| Approach | What happens |
|---|---|
| A. Baseline | The question is turned into a vector; the 15–20 closest posts are retrieved with the router's filters |
| B. HyDE | The LLM writes several hypothetical posts; their vectors are averaged into the query vector |
| C. Candidate verification | The LLM checks the baseline's candidates and keeps and re-ranks only the relevant ones |

Metric: relevance of the retrieved posts against hand-labelled relevant posts.

### Experiment 3: photo search

Does rewriting the query into visual descriptions, alone or combined with verification by a vision-language model, improve retrieval over an off-the-shelf CLIP? See [`photo_search/README.md`](photo_search/README.md).

### Answer generation

Answers to qualitative questions use only the retrieved posts, cite them, and refuse when there is no evidence. Measured: validity of citations and the share of correct refusals on unanswerable questions. `answer.py` (2026-12-20): the 20 retrieved posts (the first 350 characters of each; until 2026-12-24 the first 8 posts with 600 characters, too few for an overview; 20 posts are ~3,000 prompt tokens, within the 4,096-token context) go to the model, which writes 3–6 sentences in the language of the question, grouped by kinds of activities, with at most 3 post numbers in brackets per statement (with 20 posts it cited all of them at once, [2, 3, … 20], 2026-12-24; an answer without any citation and longer than one sentence is asked once more with a reminder: it happened once; the rule alone did not hold, so code keeps the first 3 numbers of longer brackets, `Trim`: earlier posts are closer to the question, every kept number was cited by the model; invalid numbers are counted before trimming), without naming individual people and with the posts' own terms in quotes; numbers outside the list are logged as invalid citations.

### Router

`router.py`: the language model picks the route (`count`, `posts`, `both` — numbers and an answer from posts together, `photos`) and the filters stated in the question (period, region, institution types, event formats — the last only for the dashboard) from a description of the routes and eight examples. The model returns one region; groups of regions are found by code in the question itself (`Group`, `GROUP_PATTERNS`: «приграничные регионы», «на границе с Украиной», the eight federal districts by name, abbreviation or common name such as «Сибирь», «Поволжье», «Дальний Восток») and replaced by their regions (`GROUPS`, `Route.regions`; added 2026-12-23: before, «школы приграничных с Украиной регионов» lost the region filter). Regions bordering Ukraine are the five with a land border before 2014: Белгородская, Брянская, Воронежская, Курская, Ростовская области (Crimea is itself an annexed part of Ukraine and is not in the group); federal districts follow the Russian division (Crimea and Sevastopol in the Southern district). Templates, the fallback SQL ("Regions in the database: …", `p.region IN (…)`) and the dashboard filter by the whole list. Its accuracy is to be measured on the test questions of all three experiments (each has a known route).

## Data

The final event dataset (`data/events/final/events.csv.gz`, 992k events, and `publics.csv` with institution type and region) built by the data pipeline (`collection/` … `dataset/`, see the [main README](../README.md)), loaded into PostgreSQL tables `events` and `event_publics` by `database/load_final.py`; photo embeddings go to table `photos` (`database/load_embeddings.py`), post text embeddings to `post_embeddings` (`database/load_post_embeddings.py`). See [`data/README.md`](../data/README.md).

## Structure (parts not yet written are marked *planned*)

```
rag_tool/
├── README.md
├── docs/               proposals, photo search report and evaluation
├── questions/          planned: test set: quantitative, qualitative and unanswerable questions with reference answers
├── router.py           planned: strategies (SQL, text search, photo search) and filters
├── sql/                Experiment 1: llm_sql.py (approach 1, LLM-written SQL), templates.py (approach 2, templates with fallback)
├── text_search/        Experiment 2: post embeddings (bge-m3), baseline retrieval; HyDE and verification planned (see text_search/README.md)
├── photo_search/       Experiment 3: CLIP photo search (ML course project)
├── llm.py              call of the language model (API or Ollama), shared by the router, SQL and answers
├── router.py           router: route (count / posts / both / photos) and filters from the question, groups of regions
├── answer.py           answer from the retrieved posts with citations and refusals
├── evaluate.py         planned: metrics for Experiments 1–2 and answer generation
├── notebooks/          planned: error analysis
└── app/                interface: photo search, dashboard hidden for now (see app/README.md); faces are blurred
```

## Status

Interface (`app/`): one tool (2026-12-20): a question → the router (`router.py`) → numbers: a text answer and a dashboard for the question (Experiment 1, approach 2 with approach 1 as fallback), an answer from posts with citations (Experiment 2, approach A + `answer.py`) or photos (Experiment 3, approach B; A only as fallback, C removed from the interface on 2026-12-24 after evaluation 2). Faces are blurred (`app/faces.py`). Text search (`text_search/`): embeddings of all 992,289 posts computed on Hábrók (bge-m3, 22 min on an A100), loaded into `post_embeddings` and indexed (HNSW, 12 min; search ~0.3 s); next: the test set of questions, approaches B and C.
