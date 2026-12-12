# Text search

Retrieval of posts for qualitative questions: Experiment 2 of the thesis ([RAG tool](../README.md), proposal: [`thesis_proposal.pdf`](../docs/thesis_proposal.pdf)).

| Approach | What happens |
|---|---|
| A. Baseline | The question is turned into a vector; the 15–20 closest posts are retrieved with the router's filters |
| B. HyDE | The LLM writes several hypothetical posts; their vectors are averaged into the query vector |
| C. Candidate verification | The LLM checks the baseline's candidates and keeps and re-ranks only the relevant ones |

## Model

`BAAI/bge-m3` (dense vectors, 1024-dim, L2-normalized, [CLS] pooling, no query instruction). Multilingual, so a question in English finds posts in Russian; context of 8192 tokens, so posts are not split into chunks: half of the posts are shorter than 643 characters, 99% shorter than 2,489 (~700 tokens); posts longer than 2,048 tokens are truncated. Posts and questions are encoded by the same function, `encoder.Encode`.

## Structure

```
text_search/
├── encoder.py          bge-m3 encoder: posts on GPU (fp16), questions on CPU (fp32)
├── embed_posts.py      embed: post texts → shards; merge: shards → one matrix + ids
├── retrieve.py         approach A: nearest posts in pgvector with filters (Filters shared with photo search)
└── slurm/
    └── embed_posts.sh  job for the Hábrók cluster (University of Groningen): embed + merge
```

## Pipeline

1. **Embeddings** on Hábrók: download the model once on the login node (command at the top of `slurm/embed_posts.sh`), copy `events.csv.gz` to `/scratch/$USER/final/`, then `sbatch rag_tool/text_search/slurm/embed_posts.sh`. Shards of 10,000 posts go to `/scratch/$USER/embeddings/bge_m3_posts/`; a rerun skips finished shards; at the end `merge` writes `merged/embeddings.npy` (float16, ~2 GB) and `merged/ids.csv`.
2. **Copy** `merged/` to `data/embeddings/bge_m3_posts/merged/`.
3. **Load** through the SSH tunnel (the writing role connects only from the server): `DB_HOST=localhost .venv/bin/python scripts/database/load_post_embeddings.py --emb data/embeddings/bge_m3_posts/merged/embeddings.npy --ids data/embeddings/bge_m3_posts/merged/ids.csv` → table `post_embeddings` (`event_id`, `embedding halfvec(1024)`).
4. **Index** on the database server: `scripts/database/post_embeddings_index.sql` (HNSW, cosine; read access for `app_reader`).
5. **Check**: `.venv/bin/python rag_tool/text_search/retrieve.py "что школы отправляют на фронт" -k 10`.

Local test (2026-12-11, M1 CPU, first 300 posts of `events.csv.gz`): ~1 post/s on CPU, norms 1.000. The closest posts to "дети плетут маскировочные сети" were about weaving nets (cosine 0.72, 0.67, 0.67); to "письма солдатам на фронт", letters to soldiers; the English question "what do schools send to the front?" found Russian posts about parcels for soldiers (0.56–0.60).

## Status

Encoder, embedding job, loader and approach A are written and tested locally on 300 posts. Next: the full run on Hábrók, loading, then approaches B and C and the test set of questions.
