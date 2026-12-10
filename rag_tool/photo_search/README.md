# Photo search

Search with Russian queries over photos that Russian schools, kindergartens, colleges and universities post on VK about military-patriotic events. This is the Machine Learning course project and Experiment 3 of the thesis ([RAG tool](../README.md)). Proposal: [`ml_project_proposal.pdf`](../docs/ml_project_proposal.pdf).

## Research question

Which approach best retrieves relevant photos from posts by Russian educational institutions about military-patriotic events, given queries in Russian?

| Approach | What happens |
|---|---|
| A. Baseline | The Russian query goes to a multilingual CLIP as is; the closest photos are returned |
| B. Visual description | An LLM rewrites the query into visual descriptions (3 in Russian, 3 in English); their CLIP vectors are averaged into one query vector |
| C. Description + verification | As in B, then a vision-language model checks the top candidates (yes/no) and re-ranks them |

## Data and models

- **Photos:** ~4.3M photos from 858k war-related event posts (2022–2026), embedded once and stored in PostgreSQL + pgvector (HNSW index), with filters by period, region, institution type and event format.
- **CLIP:** MetaCLIP 2 worldwide ViT-H/14, 378 px (`facebook/metaclip-2-worldwide-huge-378`), trained on captions in 300+ languages, so it takes Russian queries directly.
- **B, query rewriting:** Qwen3-VL-4B in Ollama. A small glossary turns local symbols (St George ribbon, Hero's Desk, letter Z, trench candles, Yunarmiya…) into how they look; only the entries for words in the query are sent.
- **C, verification:** the same Qwen3-VL-4B in llama.cpp. The score is P("yes") from the first-token logprobs; about 6 s per photo on CPU.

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

## Run

```bash
.venv/bin/python rag_tool/photo_search/search/search.py "окопные свечи" -k 10 --region "Свердловская область" --type школа
```

The interface (Streamlit, A/B/C, faces blurred) is in [`../app`](../app/README.md). Photos come from VK and show children, so they are never stored in the repository.

## Status

- Done: embeddings of all photos, pgvector search with filters, approaches A, B and C, interface.
- Next: evaluation. Hand-labelled relevance of the top 20 of each approach on test queries of two groups (generic scenes, culture-specific symbols), precision@20, time per query, error analysis.
