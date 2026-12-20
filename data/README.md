# Data

The data is not stored in the repository: it is large (posts, photos) and part of it contains personal data (names of school staff). Only this description and the two public tables in `reference/` are tracked.

```
data/
├── reference/          public reference tables (tracked in git)
├── vk/                 VK: groups, group websites, posts
├── sites/              institutions' websites
│   ├── raw/            raw scraping output (*_raw.jsonl)
│   ├── info/           institution info per platform
│   ├── people/         staff lists — personal data, never published
│   └── documents/      catalogue of school documents
├── orgs/               matching publics with organizations; final institutions table
├── events/             war-related event posts (LLM output)
├── annotation/         hand labels and their comparison with the LLM
├── photos/             photos of event posts
├── letters/            transcribed letters to soldiers from photos (pilot)
├── embeddings/         CLIP embeddings of photos; bge-m3 embeddings of post texts
├── models/             local model weights (query encoder)
├── procurement/        public procurement contracts of schools (Clearspending)
└── logs/               error logs of the scrapers; benchmark logs
```

| Folder | Contents | Produced by |
|---|---|---|
| `reference/` | `id_groups.csv` (VK ids of all scraped groups), `PopulationData.csv` (population of settlements). **Tracked in git** | — |
| `vk/` | `groups_sites.csv` (website links of groups), `public_kind.csv` (hand labels: institution / association / teacher page / irrelevant), `cities_50k.csv`, `groups_info.jsonl`, `city_regions.csv` (region and district of VK cities of publics without a region: `city_id`, `city_name`, `vk_title`, `vk_area`, `vk_region`, `vk_country`, `region` = reference spelling); `posts/` — raw posts (`posts*.jsonl`, loaded into PostgreSQL) | `collection/vk/*`, `dataset/get_city_regions.py` |
| `sites/raw/` | raw output of website scraping: `gosweb_*`, `sveden_*`, `mskobr_*`, `tatar_*` (large ones gzipped: `*.jsonl.gz`) | `collection/sites/get_{gosweb,sveden,mskobr,tatar}.py` |
| `sites/info/` | institution info (type, INN, address…): `school_info.csv`, `kindergarten_info.csv` (gosweb), `sveden_`, `mskobr_`, `tatar_school_info.csv` | same |
| `sites/people/` | staff lists with names, positions, courses. **Personal data: never publish** | same |
| `sites/documents/` | `documents_raw.jsonl.gz` (raw crawl: one line per website visit with the pages crawled and every document link found, with its text, heading and itemprop) → `school_documents.csv.gz` (10.8M rows, one row per document link: `ids`, `doc_type`, `school_year`, `date`, `link_text`, `url`, …) and `school_documents_sites.csv` (one row per site); `document_type_examples.csv` (5 random links per document type) | `collection/sites/get_documents.py` |
| `orgs/` | `reference_publics.csv` (reference table of publics), `orgs_sites.csv`, `groups_orgs_merged.xlsx`, `dadata.csv` + `dadata_raw.jsonl`; final tables `institutions.csv`, `sites_data_summary.csv`, `director_dates.csv`, `director_years.csv`, `region_by_name.csv` (region of 493 publics with no region by other sources, from their name, description and site: `id`, `region` (empty = no sign), `evidence`, `labelled_by`) | `dataset/*` |
| `events/` | `final/` — **the final dataset** (see below); `topics/` — raw LLM output; `keywords/` — keyword-filtered posts; `emotions/` — children's emotions in posts of formats 1–2 (see below); `archive/` — zip archives from Google Drive | `filtering/filtering_keywords.py`, `llm_labelling/llm.ipynb`, `dataset/build_final_events.py` |
| `annotation/` | `events_manual.csv` (632 posts, event yes/no), `categories_manual.csv` (500 posts, event formats), `categories_llm_vs_manual.csv` (comparison) | hand labelling, `llm_labelling/evaluate_categories.py` |
| `photos/` | photos of event posts (see below) | `collection/vk/get_photos.py` |
| `letters/` | `pilot/`, `pilot_clip/`, `top_1k/` — pilots of transcribing letters to soldiers; `clip/` — CLIP "letter" scores of all photos of posts about letters; `all/` — final results; `landing/` — landing page (see below) | `letters/*` |
| `embeddings/` | CLIP embeddings of photos (see below) | `rag_tool/photo_search/embed_photos.py` |
| `embeddings/bge_m3_posts/` | bge-m3 embeddings of post texts (see below) | `rag_tool/text_search/embed_posts.py` |
| `models/` | `metaclip2-h378-text/`: text part of MetaCLIP 2 in fp16 (`model.safetensors` 2.45 GB, `config.json`, tokenizer) for encoding search queries | `rag_tool/photo_search/search/text_encoder.py export` |
| `procurement/` | contracts of schools by INN, 2022–2023 (see below) | `collection/procurement/get_contracts.py` |
| `logs/` | `*_errors.log` | scrapers |
| `logs/` | `verify_benchmark_2026-12-01_ollama.log`, `verify_benchmark_2026-12-02_llamacpp.log`: speed and verdicts of approach C (Ollama; llama-server with 256/512 image tokens, F16/Q8_0 projector) | `rag_tool/photo_search/search/verify.py` |
| `logs/` | `rewrite_benchmark_2026-12-01.log`: speed and descriptions of approach B per LLM and setting (lines `BENCH`, `BENCH_SUMMARY` from the Space logs) | `rag_tool/photo_search/search/rewrite_benchmark.py` |

## Final dataset: `events/final/`

**The final event posts are `events/final/events.csv.gz`** (992,289 posts from 50,529 publics, ~340 MB) **with `events/final/publics.csv`** (one row per public). Built by `dataset/build_final_events.py` from the raw LLM output in `topics/`:

- publics of type `школа`, `детсад`, `школа_детсад`, `объединение при школе`, `объединение при детсаде`, `колледж`, `вуз` are kept;
- only non-educational and out-of-scope accounts are dropped (`другое`, `удалённая страница`: 2,346 publics, 15,477 posts): music, art and sports schools, other additional education (ДДТ, ЦДО), private courses, centres for children without parental care, care homes, institutes for teacher training (ИРО, ДПО), publics hand-labelled irrelevant in `vk/public_kind.csv`;
- publics typed `другое` in `orgs/institutions.csv` are re-checked by their current name in the posts and their description (`type_source` = `recheck`, 239 publics): renamed publics, colleges named only by an abbreviation («ЛТПИТУ» — «Official group of Lebedyan technical college…»), preschool departments of schools («ДО «Берёзка» МОУ СОШ № 1» — «ДО» = дошкольное отделение, unlike «МБУ ДО» = additional education), groups and associations of schools named in the description («Юнармейский отряд» — «…в МБОУ "Лицей № 18"»);
- the duplicate post is removed;
- `category_ids` is re-parsed from the model answer: digits inside the free text of format 8 are ignored ("Зарница 2.0", "Пост №1"), the explanation the model sometimes adds after the list is ignored; the order of the model answer is kept.

`events.csv.gz`:

| Column | Meaning |
|---|---|
| `id` | `<owner_id>_<post_id>`, unique post id |
| `owner_id`, `post_id` | VK group id (negative) and post id |
| `post_date`, `post_text` | post date and text |
| `category_ids` | event formats 1–8, comma-separated, in the order of the model answer (8 = other); empty for 531 posts with an unparsable answer |
| `llm_response_topic` | raw answer of the format classifier (free text of format 8 in brackets) |

`publics.csv` — all 52,875 publics that have event posts (join on `id` = `abs(owner_id)`):

| Column | Meaning |
|---|---|
| `id`, `public_name`, `public_description` | VK public |
| `city_id`, `city_name` | city of the public in VK |
| `n_posts` | event posts in `topics/` |
| `institution_type`, `type_source` | type from `orgs/institutions.csv` (`institutions`), by keywords in the public name in the posts for publics missing there (`name`), or re-checked by name and description (`recheck`) |
| `inn`, `site` | INN and website of the institution |
| `region`, `region_source` | region, first available of: `orgs/reference_publics.csv` (`reference`); the region code in the INN, its first two digits (`inn`; agrees with `reference` for 99.9% of 28.5k publics); the VK city when ≥95% of publics of that city with a known region share one (`city`); a hand-checked list of Crimean VK cities (`crimea_city`; the reference has almost no Crimean publics); the region VK itself gives for the city (`vk_city`, `vk/city_regions.csv` from `dataset/get_city_regions.py`: villages with too few publics for `city`; agrees with the known region for 191 of 192 checked cities); the region read from the name, description and site of the public (`by_name`, `orgs/region_by_name.csv`, labelled by Claude on 2026-12-20). Known for 99.8% of kept publics (99.9% of posts; 90 publics without any sign of their region); `--publics-only` rebuilds only this file |
| `kept` | the public's posts are in `events.csv.gz` |

### Raw LLM output: `events/topics/`

`llm_topics_1..18.csv`: about 1.0M posts from 52.9k publics, January 2022 to June 2026, every post classified by the LLM as a war-related event. Columns: `id`, `owner_id`, `post_id`, `post_text`, `post_date`, public metadata (`public_name`, `public_description`, `city_id`, `city_name`), `llm_response` (event filter, `ДА`), `llm_response_topic` (raw format answer), `category_ids` (formats parsed at classification time; contains the errors fixed in `final/`).

The zip archives in `events/archive/` also contain `llm_filter_1..11.csv`, the intermediate event / not-event step. Every post marked `ДА` there is in `topics`.

## Emotions: `events/emotions/`

`emotions_categories_1_2.csv` — one row per post of formats 1 or 2 (525,800 posts): `id`, `emotions` (children's emotions in dictionary form, found in the post text), `emotions_unverified` (named by the model but not found in the text), `emotions_stoplist` (words removed as non-emotions: support, care, warmth…), `emotions_merged` (same, with forms of one root merged: гордиться, гордый → гордость), `llm_response_emotions` (raw model answer), `truncated`. Raw model output by batch: `parts/part_*.csv`. `emotions_summary.csv` — one row per merged emotion: `n_posts`, `variants` (merged forms with their counts) and links to 5 random example posts (`example_N_url`).

## Photos: `photos/`

| File | Contents |
|---|---|
| `photos.csv` | one row per photo: `owner_id`, `post_id`, `photo_n`, `photo_id`, `from_repost`, `width`, `height`, `url` (largest size), `url_604`, `file` |
| `posts_status.csv` | one row per event post: `status` (`ok` / `not_found` = deleted), `n_photos` |
| `images/<group id>/<post_id>_<photo_n>.jpg` | downloaded photos (optional, not downloaded at the moment) |

About 4.66M photos from 928k posts. VK photo URLs may stop working over time. Posts of the final dataset (`events/final/events.csv.gz`): 857,935 with photos, 4,332,864 photos; photos of other posts are skipped.

## Photo embeddings: `embeddings/`

One folder per run, e.g. `embeddings/metaclip2_h378_pilot3000/` (pilot: 3,000 photos, 375 posts per event format, one random photo per post), `metaclip2_h378_trial50k/` (50,000 photos sampled the same way), `metaclip2_h378_full/` (all photos of the final dataset; shards in `part_00/`…`part_11/`, one `manifest.csv` at the top). Model `facebook/metaclip-2-worldwide-huge-378`; images are downloaded into memory and not stored.

| File | Contents |
|---|---|
| `manifest.csv` | photos to embed: `owner_id`, `post_id`, `photo_n`, `photo_id`, `url`, `url_604`, `category_ids` |
| `emb_XXXXX.npy` | float16 array N × 1024, L2-normalized |
| `ids_XXXXX.csv` | `photo_id` of each row of the matching `emb_XXXXX.npy` |
| `failed.csv` | photos that could not be downloaded: `photo_id`, `error` |
| `meta.json` | model name, dimension, normalization |
| `merged/embeddings.npy` | all shards of a run in one float16 matrix N × 1024 (`rag_tool/photo_search/index/merge_shards.py`) |
| `merged/photos.csv` | `row`, `photo_id`, `owner_id`, `post_id`, `photo_n`, `category_ids` for each row of `merged/embeddings.npy` |

## Post text embeddings: `embeddings/bge_m3_posts/`

Dense `BAAI/bge-m3` vectors of the texts of all posts in `events/final/events.csv.gz` (one vector per post, no chunking; longer than 2,048 tokens truncated). Computed on Hábrók; only `merged/` needs to be copied here.

| File | Contents |
|---|---|
| `emb_XXXXX.npy` | float16 array N × 1024, L2-normalized; shards of 10,000 posts, posts sorted by text length (longest first) |
| `ids_XXXXX.csv` | `event_id` (= `id` in `events`) of each row of the matching `emb_XXXXX.npy` |
| `meta.json` | model, dimension, pooling, max tokens, number of posts, number truncated |
| `merged/embeddings.npy` | all shards in one float16 matrix N × 1024 (`embed_posts.py merge`); loaded into table `post_embeddings` by `database/load_post_embeddings.py` |
| `merged/ids.csv` | `row`, `event_id` for each row of `merged/embeddings.npy` |

## Letters to soldiers: `letters/`

Pilot of transcribing letters and postcards to soldiers from photos ([`letters/`](../letters/README.md)). Computed on Hábrók; copy the folder here for labelling. Transcripts contain children's names: never publish.

| File | Contents |
|---|---|
| `sample.csv` | 300 photos, one random photo from each of 300 random posts about letters: `n`, `photo_id`, `event_id`, `owner_id`, `post_id`, `photo_n`, `url`, `url_604` |
| `sample_stats.json` | number of posts about letters, of their photos, the regex and the seed |
| `clip_scores.csv` | `photo_id`, `clip_letter`, `clip_other`, `clip_score` (MetaCLIP 2) |
| `transcripts_TAG.jsonl` | one VLM answer per photo: `type`, `author` (child / adult / soldier / unknown; absent in runs before 2026-12-16), `readable`, `text`, `raw`, `tokens`, `seconds` (`TAG` = model, e.g. `qwen3vl8b`) |
| `review_TAG.html` | page for hand labelling (`review.py`) |
| `labels_TAG.csv` | hand labels: `letter`, `readable`, `quality` (0/1/2), `note` |
| `letters_TAG.csv` | transcripts without the repetitions of a looping VLM (`clean.py`), one row per photo: `photo_id`, `event_id`, `owner_id`, `post_id`, `type`, `author`, `readable`, `hit_limit`, `tokens`, `loops` (repeats collapsed), `dropped_letters` (near-copies of a letter dropped), `cleaned`, `words_raw`, `words`, `repeated_raw`, `repeated` (share of repeated 6-grams before and after), `n_letters`, `text` |
| `emotions_TAG.csv` | emotions the letter's author names about themselves (`emotions.py`; same columns as `events/emotions/emotions_categories_1_2.csv`): `photo_id`, `event_id`, `author`, `words`, `emotions`, `emotions_unverified`, `emotions_stoplist`, `emotions_merged`, `llm_response_emotions`, `truncated` |
| `emotions_summary_TAG.csv` | children's letters only (adults, soldiers and unknown authors left out); one row per merged emotion, like `events/emotions/emotions_summary.csv` (`emotions.py`): `emotion`, `n_letters`, `n_posts`, `share_letters` (of children's letters with ≥ 5 words), `variants` (merged forms with their counts), `example_1_url`…`example_5_url` (VK links to the photos of random letters with this emotion, one per post), `example_1_text`…`example_5_text` (their cleaned transcriptions) |
| `verified_TAG.csv` | fragments checked by two readings (`verify.py`), one row per photo: `photo_id`, `event_id`, `type`, `author`, `readable`, `greetings` (lines starting with a greeting in the whole reading), `pile` (pile of letters: fragments dropped), `words_full`, `words_halves`, `words` (checked), `n_fragments`, `fragments` (one per line), and after `emotions.py --source verified` `genre` (`письмо` / `сочинение` / `другое`, LLM), `llm_response_genre` and the emotion columns of `emotions_TAG.csv` (`emotions` … `truncated`; letters only, empty below 5 checked words); the readings themselves are `transcripts_TAG_{full,top,bottom}.jsonl`. That run also writes `emotions_summary_verified_TAG.csv` and `soldier_letters_verified_TAG.csv` |
| `soldier_letters_TAG.csv` | soldiers' replies, one row per photo (`emotions.py`): `post_url`, `photo_url`, `emotions` (merged), `text` |
| `letters_texts_TAG.csv` | every letter with text (`genre` = letter, VLM type letter or postcard; `emotions.py`): `text`, `photo_url` |

`letters/pilot_clip/` has the same files for the pilot above the CLIP threshold: 60 photos, one from each of 60 random posts with a photo scoring ≥ 0.076 (`sample.py --clip`); `sample_stats.json` there has the source, threshold and number of photos above it (9,553). `letters/top_1k/` has the same files for the 1,000 photos with the highest CLIP score (`sample.py --clip --top`, scores 0.102–0.161, 861 posts); transcripts made with a repetition penalty are tagged `_rp105`. `letters/top_500/` — the first 500 of them, read in fragments by Qwen3-VL-32B (tag `qwen3vl32b_frag`). Its `verified_qwen3vl32b_frag.csv` also has `clip_pile` (CLIP pile score, > -0.01 = pile of letters). `letters/rest/` — the other photos scoring ≥ 0.076 without `top_500` and without CLIP piles (`sample.py --top --n 0 --exclude --drop-piles --parts 4`): `piles.csv` (5,251 dropped photos with `clip_pile`), `sample_stats.json`, and `part1`…`part4` (3,802 photos in all, every 4th row by score) with `sample.csv`, `clip_scores.csv` (+ `clip_pile`) and the same 32B fragment files as `top_500`. `letters/all/` — `top_500` without CLIP piles (296 photos) merged with `rest` part1–4, photos reposted in two posts kept once (4,084 photos, 3,086 posts): `verified_qwen3vl32b_frag.csv` (first column `sample` = top_500 / part1…part4, with the emotion columns), `emotions_summary_verified_qwen3vl32b_frag.csv`, `soldier_letters_verified_qwen3vl32b_frag.csv`, and `letters_texts_verified_qwen3vl32b_frag.csv` — every text with `genre` = letter (essays and retellings dropped) and VLM type letter or postcard: `text` (checked fragments, one per line), `photo_url`. `before_genre/` keeps these files from before the genre filter (emotions of all texts, `letters_texts.csv` with 3,795 rows). `all/translations_en.json` — English translations of the word and emotion examples shown on the landing page (the highlighted word marked with `**` in both) (`{example: translation}`, written by hand).

`letters/landing/` — the static landing page about the letters (`letters/landing/build.py`): `index.html`, `style.css`, `wordcloud.png`, `img/` (gallery photos with faces blurred), `gallery.json` (photo_id → image file, so photos are not downloaded again), `examples_to_translate.json` (word and emotion examples without a translation yet). Names in the texts are masked, but they can be visible on the photos: decide before publishing.

`letters/clip/` (`clip_filter.py`): `clip_scores.csv.gz` — all 945,385 scored photos of posts about letters (`photo_id`, `event_id`, `owner_id`, `post_id`, `photo_n`, `url`, `url_604`, `clip_letter`, `clip_other`, `clip_score`), sorted by score; `clip_stats.json` — counts, quantiles and the CLIP descriptions; `preview.html` — photos per score band (faces not blurred: local only).

## Procurement contracts: `procurement/`

Contracts (44-FZ and 223-FZ) signed by schools in 2022–2023, from the API of Clearspending («Госзатраты», `openapi.clearspending.ru`), which republishes the Unified Procurement Information System (zakupki.gov.ru). Customers are the publics of the final dataset with type `школа` or `школа_детсад` and a known 10-digit INN (~24.4k INNs). Clearspending stops in mid-2024, and the EIS open FTP closed in January 2025, so later years are not covered. Small purchases (up to 600k RUB) are often not in the contract registry.

| File | Contents |
|---|---|
| `contracts_raw_2022-2023.jsonl.gz` | one line per contract: `inn`, `contract` (API record without procedure stages, attachments, scans and supplier contact names) |
| `status_2022-2023.csv` | one line per request of an INN: `status` (`ok`, `not_found` = no contracts in the period, `error`), `total`, `saved`, `pages`, `fetched_at`; the last line per INN counts |
| `contracts_2022-2023.csv.gz` | one row per contract: `inn`, `public_ids` (`;`-separated VK ids), `institution_type`, `region`, `customer_name`, `reg_num`, `fz`, `sign_date`, `price`, `placing_way`, `stage`, first supplier (`supplier_inn`, `supplier_name`), first item (`product_main`, `okpd2_main`), `document_base`, `contract_url` |
| `products_2022-2023.csv.gz` | one row per contract item: `inn`, `reg_num`, `sign_date`, `n`, `name`, `okpd2_code`, `okpd2_name`, `quantity`, `okei`, `price`, `sum` |
