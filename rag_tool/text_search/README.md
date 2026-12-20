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
    ├── embed_posts.sh  job for the Hábrók cluster (University of Groningen): embed + merge
    └── load_db.sh      job for Hábrók: SSH tunnel + loading into post_embeddings
```

## Pipeline

1. **Embeddings** on Hábrók: download the model once on the login node (command at the top of `slurm/embed_posts.sh`), copy `events.csv.gz` to `/scratch/$USER/final/`, then `sbatch rag_tool/text_search/slurm/embed_posts.sh`. Shards of 10,000 posts go to `/scratch/$USER/embeddings/bge_m3_posts/`; a rerun skips finished shards; at the end `merge` writes `merged/embeddings.npy` (float16, ~2 GB) and `merged/ids.csv`.
2. **Load** straight from Hábrók: `sbatch rag_tool/text_search/slurm/load_db.sh` → table `post_embeddings` (`event_id`, `embedding halfvec(1024)`). The writing role connects only from the database server itself, so the job opens an SSH tunnel with the key `~/.ssh/id_db_tunnel` as user `pgtunnel`, who can only forward port 5432 (no shell); the server host is `DB_SERVER` in `.env` (else `DB_HOST`). From a Mac with the tunnel open: `DB_HOST=localhost .venv/bin/python database/load_post_embeddings.py --emb .../embeddings.npy --ids .../ids.csv`.
3. **Index** on the database server: `database/post_embeddings_index.sql` (HNSW, cosine; read access for `app_reader`).
4. **Check**: `.venv/bin/python rag_tool/text_search/retrieve.py "что школы отправляют на фронт" -k 10`.

Local test (2026-12-11, M1 CPU, first 300 posts of `events.csv.gz`): ~1 post/s on CPU, norms 1.000. The closest posts to "дети плетут маскировочные сети" were about weaving nets (cosine 0.72, 0.67, 0.67); to "письма солдатам на фронт", letters to soldiers; the English question "what do schools send to the front?" found Russian posts about parcels for soldiers (0.56–0.60).

## Status

Done (2026-12-20): embeddings of all 992,289 posts (Hábrók, A100, 22 min; norms 0.9999–1.0001; 72 posts longer than 2,048 tokens truncated), loaded into `post_embeddings` from Hábrók through the tunnel, HNSW index built on the server in 12 min (graph fits into `maintenance_work_mem`, peak backend memory 2.6 GB). Approach A works: search takes ~0.3 s, encoding the question on a Mac CPU ~20 s (mostly loading the model). Next: the test set of questions, approaches B and C.
