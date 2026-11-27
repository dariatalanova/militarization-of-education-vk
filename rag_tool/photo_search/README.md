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
├── embed_photos.py     photo embeddings (MetaCLIP 2) → shards on disk, later pgvector
├── index/merge_shards.py  merges shards into one embeddings.npy + photos.csv
├── slurm/              Slurm jobs for the Hábrók cluster
├── queries/            test queries (generic scenes, culture-specific symbols) and relevance labels
├── search/             baseline (A), query rewriting (B), VLM re-ranking (C)
├── evaluate.py         precision@20, time and compute per query
└── notebooks/          error analysis
```

## Model

MetaCLIP 2 worldwide ViT-H/14 at 378 px (`facebook/metaclip-2-worldwide-huge-378`, 1024-dim). Trained from scratch on image–caption pairs in 300+ languages from worldwide data, so it understands Russian queries (approach A) and English descriptions (approach B), and suits photos from non-Western schools. The 378 px version keeps small details of children's crafts. Models are not compared in the thesis; the fallback is `jina-clip-v2`.

## Embeddings

`embed_photos.py` downloads photos into memory (`url_604`, fallback `url`), embeds them on GPU and keeps only the vectors; it can be stopped and restarted without losing work. Only photos of posts in `data/events/final/events.csv.gz` are used. On the Hábrók cluster:

```bash
python3 -m venv ~/venvs/photo_search   # Python 3.11; torch, transformers>=4.56, sentencepiece, pandas, pillow, requests
sbatch rag_tool/photo_search/slurm/embed_photos.sh            # pilot: 3,000 photos
```

The job runs independently of the terminal session; the log goes to `/scratch/$USER/logs/embed_photos_<job id>.log`.

Full run (all ~4.59M photos) as a Slurm array of 12 parts, ~380k photos each (≈2 h at ~57 photos/s on an A100), at most 6 at a time:

```bash
M=$(sbatch --parsable rag_tool/photo_search/slurm/embed_manifest.sh)       # manifest.csv, CPU
sbatch --dependency=afterok:$M rag_tool/photo_search/slurm/embed_photos_full.sh
sbatch --array=I rag_tool/photo_search/slurm/embed_photos_full.sh           # resume part I if it ran out of time
```

Part I takes every 12th row of `manifest.csv` starting at I and writes its shards to `part_II/`; `search/sanity_check.py` reads shards from all subfolders.

After the run, `index/merge_shards.py` (job `slurm/merge_shards.sh`) merges all shards into `merged/embeddings.npy` (one float16 matrix, N × 1024) and `merged/photos.csv` (row number → `photo_id`, `owner_id`, `post_id`, `photo_n`, `category_ids`). This file is used for the A/B/C experiments and is the source for loading into pgvector.

## Sanity check

`search/sanity_check.py` (job `slurm/sanity_check.sh`) encodes the Russian queries of `queries/sanity_queries.csv` as is (approach A), finds the top 20 photos among the embeddings and writes `results.csv`, `summary.csv` and a local `index.html` with thumbnails (photos of children: view locally, never publish). For queries tied to an event format it reports the share of the top 20 whose post has that format; format labels belong to posts, not photos, so this is only a rough signal.

## Status

Report: [`docs/photo_search_pilot_report.md`](../../docs/photo_search_pilot_report.md).

Pilot: embeddings of 2,988 photos (375 posts per event format; 11 downloads failed). Sanity check on the pilot, share of top 20 from posts of the expected format vs. share in the whole pilot: camouflage nets 1.00 (0.16), trench candles 0.95 (0.16), letters to soldiers 1.00 (0.32), cards and drawings 0.85 (0.32), humanitarian aid 0.95 (0.22), meetings with veterans 1.00 (0.20), concerts 0.90 (0.14), lessons 0.65 (0.19), museum exhibitions 0.60 (0.15). Next: visual check of culture-specific queries (St George ribbon, letter Z, Hero's Desk, Yunarmiya).

Trial on 50,000 photos (one per post, balanced by format; `embeddings/metaclip2_h378_trial50k/`): 49,851 embedded, 146 dead links (0.3%), ~57 photos/s on an A100 (download-bound, GPU ~50% busy), 127 MB of vectors. Full run on all photos submitted on 2026-11-26.
