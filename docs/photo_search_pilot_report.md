# Photo search: pilot embeddings and sanity check

Experiment 3 of the thesis / ML course project (see [`rag_tool/photo_search/README.md`](../rag_tool/photo_search/README.md)). Date: 2026-11-26.

## Goal

Check, before embedding all 4.33M photos, that the chosen CLIP model works on this data: that the pipeline runs on the cluster, how fast it is, and whether Russian queries passed as is (approach A) retrieve relevant photos.

## Setup

| | |
|---|---|
| Model | MetaCLIP 2 worldwide ViT-H/14, 378 px (`facebook/metaclip-2-worldwide-huge-378`), 1024-dim, float16, L2-normalised |
| Why this model | trained from scratch on image–caption pairs in 300+ languages from worldwide data: Russian queries and photos from non-Western schools; 378 px keeps small details of crafts. Fallback: `jina-clip-v2`. Models are not compared in the thesis |
| Data | photos of posts in the final dataset (`data/events/final/events.csv.gz`): 857,935 posts with photos, 4,332,864 photos |
| Pilot sample | 375 random posts per event format 1–8 (3,000 posts, seed 42), one random photo per post: 2,999 photos |
| Images | downloaded into memory from VK (`url_604`, fallback `url`), embedded, discarded; nothing stored but vectors |
| Hardware | Hábrók, partition `gpushort`: embeddings on NVIDIA L40S, sanity check on V100 |
| Scripts | `rag_tool/photo_search/embed_photos.py`, `search/sanity_check.py`, `slurm/embed_photos.sh`, `slurm/sanity_check.sh`; queries `queries/sanity_queries.csv` |

## Embedding run

- 2,988 of 2,999 photos embedded; 11 downloads failed (0.4%).
- Model loading ~1.5 min; then ~43 photos/s on one L40S (3 shards of 1,000 photos, 14–32 s each).
- Projection for the full set: 4.33M photos ≈ 28 h on one GPU. The speed is probably limited by downloads from VK, not by the GPU, so the full run will be split into several jobs.

## Sanity check

14 Russian queries, passed to the text encoder as is (approach A); top 20 photos by cosine similarity among the 2,988 pilot photos.

- 9 queries describe a typical scene of one event format.
- 5 queries are generic scenes or culture-specific symbols that a general model may not know (no format attached).

**Proxy measure.** For format queries: the share of the top 20 photos whose post has the expected format, compared with the share of such posts in the whole pilot (random level). Format labels belong to posts (LLM classifier, micro F1 81.6%), not to photos: a post about a concert may show a hall, and a relevant photo may come from a post with another format. This is a rough signal, not precision.

| Query | Format | Share in top 20 | Share in pilot |
|---|---|---|---|
| плетение маскировочных сетей (weaving camouflage nets) | 2 | 1.00 | 0.16 |
| окопные свечи (trench candles) | 2 | 0.95 | 0.16 |
| дети пишут письма солдатам (children write letters to soldiers) | 1 | 1.00 | 0.32 |
| открытки и рисунки для солдат (cards and drawings for soldiers) | 1 | 0.85 | 0.32 |
| сбор гуманитарной помощи для фронта (collecting aid for the front) | 3 | 0.95 | 0.22 |
| встреча школьников с участником СВО (pupils meet a veteran) | 4 | 1.00 | 0.20 |
| концерт школьников на сцене (pupils' concert on stage) | 6 | 0.90 | 0.14 |
| классный час о героях СВО (class hour about war heroes) | 7 | 0.65 | 0.19 |
| выставка о СВО в школьном музее (war exhibition in a school museum) | 5 | 0.60 | 0.15 |

Mean over the 9 queries: 0.88 against a random level of 0.21.

Queries without a format (judged only visually, see below): дети в военной форме (children in military uniform), георгиевская лента (St George ribbon), буква Z (letter Z), Парта героя (Hero's Desk), юнармейцы (Yunarmiya members).

Cosine scores of the top 20 lie between 0.19 and 0.35; the top score of a query does not indicate whether its results are relevant (e.g. "Парта героя" has the highest top score, 0.347).

## Findings

1. The pipeline works end to end on the cluster; download failures are negligible.
2. Russian queries for concrete, visually distinctive activities (nets, candles, letters, aid boxes, meetings with soldiers, concerts) retrieve photos from posts of the right format almost without exception.
3. Lessons (format 7) and museum exhibitions (format 5) are weaker (0.65 and 0.60): photos of classrooms, screens and stands look alike across formats. These queries are the natural test cases for approaches B (visual descriptions) and C (VLM re-ranking).
4. Raw cosine scores are not comparable across queries, so a fixed similarity threshold cannot decide whether a query has relevant results.

## Limitations

- Small index (2,988 photos); in the full index of 4.33M photos the top 20 will be denser and harder to judge.
- The proxy uses post-level labels, not relevance judgements of photos. Precision@20 will be measured on hand-labelled photos (`queries/`, `evaluate.py`, planned).
- Culture-specific queries have not been checked yet.

## Next steps

1. Visual check of the top 20 (local HTML page, `/scratch/$USER/photo_search/sanity_metaclip2_h378_pilot3000/index.html`) for the culture-specific queries. The page shows photos of children and is never published.
2. Embed all 4.33M photos, split into several Slurm jobs.
3. Build the query set with relevance labels and implement approaches B and C.
