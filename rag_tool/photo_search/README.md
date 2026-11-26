# Photo search

Russian-language search over photos from posts by Russian educational institutions about military-patriotic events. This is Experiment 3 of the thesis: the photo search strategy of the [RAG tool](../README.md), chosen by its router. It is also the Machine Learning course project. Proposal: [`docs/ml_project_proposal.pdf`](../../docs/ml_project_proposal.pdf).

## Research question

Which approach best retrieves relevant photos from posts by Russian educational institutions about military-patriotic events, given queries in Russian?

| Approach | What happens |
|---|---|
| A. Baseline | The Russian query is passed to a multilingual CLIP as is; the closest photos are returned |
| B. Visual description | An LLM rewrites the query into several English visual descriptions; their CLIP vectors are averaged into one query vector |
| C. Description + verification | As in B, then a vision-language model checks the top 50–100 candidates and re-ranks them |

## Data

Photos of the final event posts: `data/photos/photos.csv` (one row per photo, links to the posts in `data/events/final/events.csv.gz`; photos of posts not in the final dataset are skipped). See [`data/README.md`](../../data/README.md).

## Planned structure

```
photo_search/
├── README.md
├── requirements.txt
├── embed_photos.py     photo embeddings (multilingual CLIP) → pgvector
├── queries/            test queries (generic scenes, culture-specific symbols) and relevance labels
├── search/             baseline (A), query rewriting (B), VLM re-ranking (C)
├── evaluate.py         precision@20, time and compute per query
└── notebooks/          error analysis
```

## Status

Photo links collected. Next: photo embeddings.
