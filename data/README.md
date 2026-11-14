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
└── logs/               error logs of the scrapers
```

| Folder | Contents | Produced by |
|---|---|---|
| `reference/` | `id_groups.csv` (VK ids of all scraped groups), `PopulationData.csv` (population of settlements). **Tracked in git** | — |
| `vk/` | `groups_sites.csv` (website links of groups), `public_kind.csv` (hand labels: institution / association / teacher page / irrelevant), `cities_50k.csv`, `groups_info.jsonl`; `posts/` — raw posts (`posts*.jsonl`, loaded into PostgreSQL) | `scripts/scraping-vk/*` |
| `sites/raw/` | raw output of website scraping: `gosweb_*`, `sveden_*`, `mskobr_*`, `tatar_*` | `scripts/scraping-sites/get_{gosweb,sveden,mskobr,tatar}.py` |
| `sites/info/` | institution info (type, INN, address…): `school_info.csv`, `kindergarten_info.csv` (gosweb), `sveden_`, `mskobr_`, `tatar_school_info.csv` | same |
| `sites/people/` | staff lists with names, positions, courses. **Personal data: never publish** | same |
| `sites/documents/` | `documents_raw.jsonl` (raw crawl) → `school_documents.csv` (one row per document link: `ids`, `doc_type`, `school_year`, `date`, `link_text`, `url`, …) and `school_documents_sites.csv` (one row per site) | `scripts/scraping-sites/get_documents.py` |
| `orgs/` | `reference_publics.csv` (reference table of publics), `orgs_sites.csv`, `groups_orgs_merged.xlsx`, `dadata.csv` + `dadata_raw.jsonl`; final tables `institutions.csv`, `sites_data_summary.csv`, `director_dates.csv`, `director_years.csv` | `scripts/merging/*` |
| `events/` | `topics/` — **the final dataset** (see below); `keywords/` — keyword-filtered posts; `archive/` — zip archives from Google Drive | `scripts/database/filtering_keywords.py`, `scripts/llm/llm.ipynb` |
| `annotation/` | `events_manual.csv` (632 posts, event yes/no), `categories_manual.csv` (500 posts, event formats), `categories_llm_vs_manual.csv` (comparison) | hand labelling, `scripts/llm/evaluate_categories.py` |
| `photos/` | photos of event posts (see below) | `scripts/scraping-vk/get_photos.py` |
| `logs/` | `*_errors.log` | scrapers |

## Final dataset: `events/topics/`

**The final event posts are `events/topics/llm_topics_1..18.csv`**: about 1.0M posts from about 52.9k publics, January 2022 to June 2026. Every post was classified by the LLM as a war-related event.

| Column | Meaning |
|---|---|
| `id` | `<owner_id>_<post_id>`, unique post id |
| `owner_id`, `post_id` | VK group id (negative) and post id |
| `post_text`, `post_date` | post text and date |
| `public_name`, `public_description`, `city_id`, `city_name` | public metadata |
| `llm_response` | answer of the event filter (`ДА`) |
| `llm_response_topic` | raw answer of the format classifier |
| `category_ids` | event formats parsed from the answer (1–8, comma-separated; 8 = other) |

Known quirks: one post appears in both `topics_1` and `topics_2`; 531 rows have an empty `category_ids`; about 350 rows got an extra id from digits in the free text of format 8 (for example "Зарница 2.0" → 2).

The zip archives in `events/archive/` also contain `llm_filter_1..11.csv`, the intermediate event / not-event step. Every post marked `ДА` there is in `topics`.

## Photos: `photos/`

| File | Contents |
|---|---|
| `photos.csv` | one row per photo: `owner_id`, `post_id`, `photo_n`, `photo_id`, `from_repost`, `width`, `height`, `url` (largest size), `url_604`, `file` |
| `posts_status.csv` | one row per event post: `status` (`ok` / `not_found` = deleted), `n_photos` |
| `images/<group id>/<post_id>_<photo_n>.jpg` | downloaded photos (optional, not downloaded at the moment) |

About 4.66M photos from 928k posts. VK photo URLs may stop working over time.
