# Photo search

Search in Russian or English over photos that Russian schools, kindergartens, colleges and universities post on VK about military-patriotic events. This is the Machine Learning course project and Experiment 3 of the thesis ([RAG tool](../README.md)).

Documents:

- [Proposal](../docs/ml_project_proposal.pdf)
- [Report](../docs/report_photo_search.pdf) (updated 2026-12-24 with evaluation 2; editable copy `report_photo_search.docx`; the first version is in git history)
- [Evaluation 1](../docs/evaluation_photo_search.csv) (2026-12-10, B with Qwen3-VL-4B, used in the report): manual relevance scores (0–2) of approaches A and B for 25 queries in Russian and English
- [Evaluation 2](../docs/evaluation_photo_search_api.csv) (2026-12-24, B and C with the API models, see Results): scores (0–3) of approaches A, B and C for the same 25 queries in both languages

**Try it:** [huggingface.co/spaces/daritalan/vk-schools](https://huggingface.co/spaces/daritalan/vk-schools) (the Space sleeps after 1 h without visitors; the first visit after that waits for it to start).

## Research question

Which approach best retrieves relevant photos from posts by Russian educational institutions about military-patriotic events, given queries in Russian or English?

| Approach | What happens |
|---|---|
| A. Baseline | The query goes to a multilingual CLIP as is; the closest photos are returned |
| B. Visual description | An LLM rewrites the query into visual descriptions (3 in Russian, 3 in English, whatever the query language); their CLIP vectors are averaged into one query vector |
| C. Description + verification | As in B, then a vision-language model checks the top candidates (yes/no) and re-ranks them |

## Data and models

- **Photos:** ~4.3M photos from 858k war-related event posts (2022–2026), embedded once and stored in PostgreSQL + pgvector (HNSW index), with filters by period, region, institution type and event format.
- **CLIP:** MetaCLIP 2 worldwide ViT-H/14, 378 px (`facebook/metaclip-2-worldwide-huge-378`), trained on captions in 300+ languages, so it takes Russian and English queries directly.
- **B, query rewriting:** since 2026-12-24 the language model of the whole tool, Qwen3-235B-A22B Instruct through the OpenRouter API (`rag_tool/llm.py`; 1.5–3 s, ~$0.0001 per query); before, Qwen3-VL-4B in Ollama (evaluation 1 and the first version of the report were made with it). A small glossary turns local symbols (St George ribbon, Hero's Desk, letter Z, trench candles, Yunarmiya…) into how they look; only the entries for words in the query are sent.
- **In the tool** (since 2026-12-24): only B; A is used only when the language model is unavailable or fails. C is not in the interface: in evaluation 2 it improved B only slightly and not significantly (see Results); `verify.py` stays for experiments.
- **C, verification:** since 2026-12-24 Qwen3-VL-235B-A22B Instruct through the API (`VLM_API_MODEL`), the larger model of the same Qwen3-VL family, only at providers that return logprobs; 8 photos at a time, the top 50 posts (as in the plan, 50–100) in ~12–15 s for ~$0.005. The photos (JPEG up to 768 px) are sent to the provider unblurred; blurring is only for showing them. Before, the same Qwen3-VL-4B in llama.cpp, about 6 s per photo on CPU, the top 30. The score is P("yes") from the first-token logprobs. Without `LLM_API_KEY` both B and C fall back to the local 4B models. The similarity cutoffs `SIM_MIN` were tuned with the rewrites of the 4B model and should be checked again.

## Results

Evaluation 2 (2026-12-24, by the author; one score per query for the photos shown, 50 queries = 25 in Russian + the same 25 in English). Scale: 3 all photos fit; 2 a few photos do not quite fit; 1 many photos only roughly fit, or most photos only show the query words as text, or only one or two photos are found but they fit; 0 most photos do not fit at all. Most queries start with «фото»/«покажи»/"photo", as a user of the tool would ask.

| | A | B | C |
|---|---|---|---|
| Mean score (0–3) | 1.64 | 2.32 | 2.40 |
| Score 3 | 12 | 27 | 29 |
| Score 0 | 4 | 0 | 1 |
| Mean, Russian / English | 1.72 / 1.56 | 2.32 / 2.32 | 2.40 / 2.40 |
| Better / same / worse than A | — | 22 / 24 / 4 | 26 / 20 / 4 |

B is better than A (sign test over the 50 queries, p = 0.0005); C is better than B in 7 queries and worse in 3 (p = 0.34, not significant); C against A p = 0.0001. B gains most on local names that CLIP does not know: Парта героя / Hero's Desk, Подарок солдату, Окна Победы, Зарница, humanitarian aid (A 0–1, B 3). C helped with St George ribbons and the school museum in English (1 → 2) and lost on the recitation contest (1 → 0, 2 → 1) and Зарница in Russian. Still weak in all approaches: letters to soldiers or veterans, army recruitment, recitation contests (1 at best).

Compared with evaluation 1 (0–2, B with the 4B model): the scales differ, so the absolute means are not comparable (A, the same model, fell from 0.71 to 0.55 of the maximum under the stricter scale). The gain of B over A: (1.56 − 1.42) / 2 = +0.07 of the maximum, B better in 12 queries and worse in 6 (p = 0.24) with the 4B model; (2.32 − 1.64) / 3 = +0.23 of the maximum, better in 22 and worse in 4 (p = 0.0005) with Qwen3-235B. With the 4B model B scored 0 in 6 queries; now B has no 0.

## Structure

```
photo_search/
├── embed_photos.py           photo embeddings on GPU (Hábrók cluster), resumable, written as shards
├── index/merge_shards.py     merges shards into one matrix for loading into pgvector
├── slurm/                    Slurm jobs for the cluster
├── queries/                  sanity_queries.csv (test queries), null_queries.csv (no matching photos expected)
└── search/
    ├── text_encoder.py       text part of MetaCLIP 2 for queries (fp16)
    ├── search.py             search over pgvector with filters (A, B); shared with the app
    ├── rewrite.py            approach B: query → visual descriptions
    ├── verify.py             approach C: VLM verification and re-ranking
    ├── sanity_check.py       quick check of approach A on the embeddings
    ├── similarity_profile.py similarity by rank: basis of the cutoff for "no results"
    └── rewrite_benchmark.py  speed of B for several LLMs and settings
```
