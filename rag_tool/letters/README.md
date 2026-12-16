# Letters to soldiers

Extracting the texts of children's letters and postcards to soldiers from the photos of school posts. The transcribed letters show what children are asked to write; later they can be added to [text search](../text_search/README.md) as documents of their own. This is an analysis next to the three experiments of the [RAG tool](../README.md), not one of them.

## Pilot

The pilot checks whether this works before the full run:

- How many photos in posts about letters show a letter at all?
- How many letters can be read?
- How correct is the VLM transcription, and does it invent text?
- Which CLIP threshold drops non-letters before the VLM?

Posts about letters are those whose text has "письмо/открытка" next to "солдат", "боец", "участник", "военный", "на фронт", "защитник" or "герой". In the final dataset this gives 201,161 of 992,289 posts; 187,766 of them have photos, 948,263 photos in total (checked 2026-12-16). The pilot samples 300 of these posts at random and takes one random photo from each.

1. `sample.py`: sample → `sample.csv` (`n`, `photo_id`, `event_id`, `owner_id`, `post_id`, `photo_n`, `url`, `url_604`), `sample_stats.json`.
2. `clip_score.py`: MetaCLIP 2, the model of the photo embeddings in the database, on `url_604` as there. Score = max similarity to descriptions of letters − max similarity to descriptions of non-letters (children at desks, group photos…) → `clip_scores.csv`.
3. `transcribe.py`: a VLM (default `Qwen/Qwen3-VL-8B-Instruct`, bf16) on the full-size photo (`url`, resized to 1,600 px on the long side) answers `TYPE` (letter / postcard / drawing / people / other), `READABLE` (full / partial / none) and `TEXT`. The text is copied as written, without corrections, with `[...]` for illegible parts and `---` between letters → `transcripts_TAG.jsonl`.
4. `review.py`: a local HTML page for hand labelling. It shows the photo and the transcription; the VLM type and CLIP score are hidden so they do not bias the labels. You label:
   - letter: yes / no;
   - can you read it yourself: full / partial / none;
   - transcription: 2 = correct, 1 = partly correct, 0 = wrong or invented.

   Labels are kept in the browser and exported as `labels_TAG.csv`. Photos are not blurred: the page is for labelling only, never publish it.
5. `evaluate.py`: computes the pilot results:
   - the share of letters and the estimated number of letter photos;
   - VLM precision and recall for "letter or postcard";
   - the CLIP threshold that keeps 95% of letters, and how many photos it leaves for the VLM;
   - readability;
   - transcription quality 0/1/2;
   - invented and missed texts;
   - seconds per photo.

Steps 1–3 run on Hábrók; steps 4–5 run locally after copying the pilot folder to `data/letters/pilot/`:

```bash
# Hábrók, login node, once: download the VLM (~17 GB); command also at the top of slurm/pilot.sh
sbatch rag_tool/letters/slurm/pilot.sh                    # sample + CLIP + VLM; rerun resumes
# Mac
.venv/bin/python rag_tool/letters/review.py --dir data/letters/pilot --tag qwen3vl8b
.venv/bin/python rag_tool/letters/evaluate.py --dir data/letters/pilot --tag qwen3vl8b
```

Another VLM for comparison: `MODEL=Qwen/Qwen3-VL-32B-Instruct TAG=qwen3vl32b sbatch rag_tool/letters/slurm/pilot.sh` (the sample and CLIP scores are reused).

## Privacy

Letters carry children's names, classes and schools. Transcripts stay in `data/` (not in git); before transcripts are shown anywhere, names must be removed.

## Structure

```
letters/
├── sample.py        sample of photos from posts about letters
├── photos.py        downloading photos from VK into memory
├── clip_score.py    CLIP "letter" score for the pre-filter
├── transcribe.py    VLM: photo type, readability, transcription
├── review.py        HTML page for hand labelling
├── evaluate.py      pilot results from the labels
└── slurm/
    └── pilot.sh     job for Hábrók: sample + CLIP + VLM
```

## Status

Code written. Tested locally: the sample (300 photos; 20 of 20 test links still download), the answer parser, and the review page and evaluation on fake labels. The CLIP and VLM steps have not run yet: they need Hábrók.
