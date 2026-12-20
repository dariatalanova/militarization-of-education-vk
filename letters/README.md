# Letters to soldiers

Extracting the texts of children's letters and postcards to soldiers from the photos of school posts. The transcribed letters show what children are asked to write; later they can be added to [text search](../rag_tool/text_search/README.md) as documents of their own. This is an analysis next to the three experiments of the [RAG tool](../rag_tool/README.md), not one of them.

## Pilot

The pilot checks whether this works before the full run:

- How many photos in posts about letters show a letter at all?
- How many letters can be read?
- How correct is the VLM transcription, and does it invent text?
- Which CLIP threshold drops non-letters before the VLM?

Posts about letters are those whose text has "письмо/открытка" next to "солдат", "боец", "участник", "военный", "на фронт", "защитник" or "герой". In the final dataset this gives 201,161 of 992,289 posts; 187,766 of them have photos, 948,263 photos in total (checked 2026-12-16). The pilot samples 300 of these posts at random and takes one random photo from each.

1. `sample.py`: sample → `sample.csv` (`n`, `photo_id`, `event_id`, `owner_id`, `post_id`, `photo_n`, `url`, `url_604`), `sample_stats.json`.
2. `clip_score.py`: MetaCLIP 2, the model of the photo embeddings in the database, on `url_604` as there. Score = max similarity to descriptions of letters − max similarity to descriptions of non-letters (children at desks, group photos…) → `clip_scores.csv`.
3. `transcribe.py`: a VLM (default `Qwen/Qwen3-VL-8B-Instruct`, bf16) on the full-size photo (`url`, resized to 1,600 px on the long side) answers `TYPE` (letter / postcard / drawing / people / other), `AUTHOR` (child / adult / soldier / unknown; `soldier` marks replies from soldiers, so they can be analysed separately), `READABLE` (full / partial / none) and `TEXT`. The text is copied as written, without corrections, with `[...]` for illegible parts and `---` between letters → `transcripts_TAG.jsonl`.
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
sbatch letters/slurm/pilot.sh                    # sample + CLIP + VLM; rerun resumes
# Mac
.venv/bin/python letters/review.py --dir data/letters/pilot --tag qwen3vl8b
.venv/bin/python letters/evaluate.py --dir data/letters/pilot --tag qwen3vl8b
```

### CLIP pre-filter and the pilot above the threshold

`clip_filter.py` (`slurm/clip_filter.sh`, CPU, ~3 min) scores all 945,385 photos of posts about letters from the ready MetaCLIP 2 vectors → `letters/clip/clip_scores.csv.gz`, `clip_stats.json`, `preview.html` (unblurred, local only). A hand check of 24 random photos per score band (2026-12-16) gave the share of photos with a single readable letter: ≥ 0.10 50%, 0.09–0.10 38%, 0.076–0.09 50%, 0.065–0.076 29%, 0.047–0.065 17%, 0.029–0.047 ~8%. The main false positives at the top are folded triangle letters and envelopes (text on the outside only) and piles of letters with text too small to read. The threshold chosen for the full run is **0.076** (the top 1%, 9,553 photos from 7,747 posts).

Before the full run, a small pilot measures transcription quality and speed on these photos: `sample.py --clip ... --min-score 0.076 --n 60` (one photo from each of 60 random posts above the threshold → `letters/pilot_clip/`), then `sbatch --gpus-per-node=a100:1 slurm/transcribe.sh` (VLM only; avoid V100: no bf16, so its speed is not representative). Steps 4–5 are the same with `--dir data/letters/pilot_clip`. In that pilot 26 of 60 answers ran into the 1,536-token limit, mostly by repeating the same text, so `transcribe.py` now uses `--repetition-penalty 1.05` and `--max-new-tokens 768`. The next run, `sample.py --clip ... --top --n 1000` (the 1,000 photos with the highest CLIP score, 0.102–0.161, from 861 posts → `letters/top_1k/`), checks this fix on a larger set.

### Cleaning repetitions and emotions in letters

Greedy generation sometimes loops: the VLM repeats a word («магазин, магазин, …»), a phrase or a whole letter after `---` until the token limit. `clean.py` (CPU, ~1 s per 1,000 photos) collapses consecutive repeats of a piece of text into one copy (pieces under 8 words only when repeated 3 times or more, so a child's own «Спасибо! Спасибо!» stays), drops letters that are near-copies of an earlier one (word similarity ≥ 0.85; the cut-off last letter is compared with the start of the earlier ones) and the cut-off copy at the end → `letters_TAG.csv`. Invented text that does not repeat cannot be found this way: hand labelling (`review.py`) measures it. On the first 631 transcripts of `top_1k` (2026-12-16): 222 (35%) hit the 768-token limit; 213 of them were cleaned, and their median length fell from 302 to 46 words (median share of repeated 6-grams 0.85 → 0.00). 22 transcripts that did not hit the limit were cleaned too: mostly the same short text repeated many times. In all, words fell from 95k to 46k. The 9 that hit the limit with nothing removed are long texts without repeats, often invented.

`emotions.py` extracts the emotions the author of a letter names about themselves («мы гордимся вами» → гордиться), with the method used for posts ([`posts_emotions/emotions.ipynb`](posts_emotions/emotions.ipynb), see below, Qwen2.5-32B-Instruct in 4 bits): the LLM writes out only the emotions named in the text, in dictionary form, and `Parse` from [`posts_emotions/parse_emotions.py`](posts_emotions/parse_emotions.py) removes non-emotions (stop list), checks that each one is in the letter and merges forms of one root (`emotions_merged`). The prompt is adapted to letters: emotions of the author, not of "children" in a teacher's report; wishes to the soldier («желаю счастья»), feelings the child ascribes to the soldier («тебе страшно», «вам тяжело»), evaluations («война — это страшно») and negations («благодаря вам мы ничего не боимся») are not the author's emotions (added after the first full run: about 3 in 4 "fear" hits in children's letters were of these kinds). Letters with fewer than 5 words are skipped → `emotions_TAG.csv`, plus counts by author (child / adult / soldier), and `emotions_summary_TAG.csv` in the format of the posts' `emotions_summary.csv`, for children's letters only: one row per merged emotion with the number of letters and posts, the share of children's letters, the merged forms with counts links to the photos of 5 random letters with this emotion (from different posts; a post often has many photos) and their cleaned transcriptions (`example_1..5_text`). Letters by adults and unknown authors are left out. Soldiers' replies are few, so they are listed as they are in `soldier_letters_TAG.csv` (post and photo link, emotions, text). So the emotions children write themselves can be compared with those schools ascribe to them in posts. `--reparse` parses saved answers again without the LLM.

```bash
# Hábrók, login node, once: HF_HOME=/scratch/$USER/hf_cache hf download Qwen/Qwen2.5-32B-Instruct; pip install bitsandbytes pymorphy3
sbatch --export=ALL,DIR=/scratch/$USER/letters/top_1k,TAG=qwen3vl8b_rp105 letters/slurm/emotions.sh   # clean.py + emotions.py
```

Among the photos of letters CLIP also lets through school work from exercise books: essays, retellings (изложения), dictations. So before the emotions the same LLM sorts each text into `genre`: `письмо` (a letter, postcard or greeting to a soldier, a soldier's reply; a text addressed to a soldier counts even if written in an exercise book), `сочинение` (essays, retellings, dictations, class and homework, stories about war heroes or relatives without an address to a soldier) or `другое` (addresses to children or teachers, posters, poems not addressed to a soldier, unclear). Emotions, the summary, the soldiers' list and `letters_texts_TAG.csv` (every letter with text whose VLM type is letter or postcard: `text`, `photo_url`) cover letters only; `--no-genre` turns this off.

With `--source verified` (`SOURCE=verified` in `slurm/emotions.sh`) the text of a letter is its checked fragments from `verified_TAG.csv` (see below), and the genre and emotion columns are written into `verified_TAG.csv` itself (photos with fewer than 5 checked words and emptied piles keep them empty); the summary, the soldiers' list and the letter texts go to `emotions_summary_verified_TAG.csv`, `soldier_letters_verified_TAG.csv` and `letters_texts_verified_TAG.csv`. Re-running `verify.py` rewrites `verified_TAG.csv` without these columns.

```bash
sbatch --export=ALL,DIR=/scratch/$USER/letters/top_500,TAG=qwen3vl32b_frag,SOURCE=verified letters/slurm/emotions.sh
```

When the Hábrók GPU queue is long, the LLM step alone runs in Google Colab: [`colab/emotions.ipynb`](colab/emotions.ipynb) (A100 or L4) takes the letters (`genre` = `письмо`, ≥ 5 words) from a `verified_TAG.csv` that already has the genre, generates the emotion answers with the prompt of `emotions.py` and saves them as it goes to `answers_TAG.csv` (`photo_id`, `llm_response_emotions`, `truncated`; a rerun skips finished letters). Put `emotions.py`, `letters/posts_emotions/parse_emotions.py` and `verified_TAG.csv` into `MyDrive/letters_emotions` first. The parsing, summary and lists then run on Hábrók without a GPU: `emotions.py --source verified --reparse --answers answers_TAG.csv`.

Another VLM for comparison: `sbatch --export=ALL,MODEL=Qwen/Qwen3-VL-32B-Instruct,TAG=qwen3vl32b letters/slurm/pilot.sh` (Hábrók sets `SBATCH_EXPORT=NONE`, so variables put before `sbatch` do not reach the job) (the sample and CLIP scores are reused).

### Fragments checked by two readings (against invented text)

The VLM does not leave illegible handwriting out: it writes plausible text instead, e.g. it kept the anchors of a real letter and replaced its political middle with an invented one. For the analysis only text actually on the photo is wanted, so whole letters are not needed. `transcribe.py --prompt fragments` asks only for fragments read with confidence (≥ 3 words), and `--view full,top,bottom --upscale` reads each photo three times: whole, and its top and bottom halves (20% overlap) upscaled to 1600 px. `verify.py` keeps a word of the whole reading only if it is part of a run of ≥ 3 words that also occurs in the halves reading; consecutive kept words make a checked fragment → `verified_TAG.csv`. `slurm/fragments.sh` runs the three readings and `verify.py` (Qwen3-VL-32B on an RTX Pro 6000, venv `~/venvs/photo_search_cu128`: torch with Blackwell kernels).

Two readings of one model fail together where the model has a strong prior. A hand check of 48 photos of `top_500` (Qwen3-VL-32B, 2026-12-16) against the photos: 11 checked fragments fully right, 22 with small misreadings that keep the meaning (Тараса Бульбу → «Параса Буббу», №75 → «575»), 9 with a word replaced by a plausible one that changes the meaning («не унывал» → «не умирал», «их гнобили» → «их любимые», «ты защищаешь» → «мы защищаем»), and 6 with invented lines (4 sure, 2 likely). All 6 were piles of 15–80 letters photographed from afar: no text is legible, and both readings write the same template («Здравствуйте, дорогие солдаты! Спасибо за то, что вы защищаете нашу страну»), often 3–4 times. So `verify.py` marks a photo as a pile (`pile`) when its whole reading has ≥ 4 lines starting with a greeting («Здравствуй…», «Дорогой…», «Уважаемый…», «Привет…») and the model itself rated it only partly readable, and drops its fragments (`--keep-piles` keeps them). On the 48 photos this removes 6 of 6 invented and 4 of 42 honest ones (legible piles); on the first 124 photos of `top_500` 23 are piles, and all 8 piles outside the checked 48 that were looked at are piles indeed. Replaced words are not caught: they count as recognition errors (about one photo in five has one).

```bash
sbatch --export=ALL,DIR=/scratch/$USER/letters/top_500,MODEL=Qwen/Qwen3-VL-32B-Instruct,TAG=qwen3vl32b_frag letters/slurm/fragments.sh
python letters/verify.py --dir /scratch/$USER/letters/top_500 --tag qwen3vl32b_frag   # any time while it runs
```

The greeting rule misses piles whose letters are legible or have few greetings: in `top_500` it marks 80 photos, but 100 more photos with checked fragments are piles too. So piles are now dropped before reading, by CLIP: `clip_filter.PileScores` gives `clip_pile` = the highest similarity to four descriptions of many letters («several handwritten letters laid out on a table», «a pile of many handwritten letters and postcards», «many letters and postcards spread out on a table, photographed from above», «a collage of many small handwritten letters») minus the highest similarity to the four single-letter descriptions of `clip_filter.py`. With `clip_pile > -0.01` a photo is a pile. On `top_500` this catches 79 of the 80 greeting piles and 99 of 102 photos with ≥ 3 greetings; in 12-photo grids checked by eye (2026-12-16) all marked photos of the remaining pool were piles, the kept ones mostly single letters, and just below the threshold piles and single letters are mixed. `verified_qwen3vl32b_frag.csv` of `top_500` got a `clip_pile` column (198 of 494 photos above -0.01).

The rest of the 0.076 pool (9,053 photos without `top_500`) minus 5,251 CLIP piles leaves 3,802 photos from 2,953 posts, split into 4 parts for parallel jobs:

```bash
python letters/sample.py --clip /scratch/$USER/letters/clip/clip_scores.csv.gz --min-score 0.076 --top --n 0 \
    --exclude /scratch/$USER/letters/top_500/sample.csv --drop-piles \
    --emb /scratch/$USER/embeddings/metaclip2_h378_full/merged --parts 4 --out /scratch/$USER/letters/rest
for k in 1 2 3 4; do sbatch --mem=32G --export=ALL,DIR=/scratch/$USER/letters/rest/part$k,MODEL=Qwen/Qwen3-VL-32B-Instruct,TAG=qwen3vl32b_frag letters/slurm/fragments.sh; done
```

## Emotions in school posts (`posts_emotions/`)

The emotions schools ascribe to children in their posts, to compare with the emotions children name in their letters. Posts of formats 1–2 (gifts and letters to soldiers; camouflage nets, trench candles), 525,800 posts.

- `emotions.ipynb` (Google Colab, Qwen2.5-32B-Instruct) — children's emotions in the posts → `data/events/emotions/parts/`
- `parse_emotions.py` — parses the saved model answers into dictionary-form emotions, checks that each emotion occurs in the post, removes non-emotions (stop list) → `data/events/emotions/emotions_categories_1_2.csv`

## Landing page

`landing/build.py` builds a static page about the letters for the Machine Learning exam (additional work) from `data/letters/all/` into `data/letters/landing/`. The page is in English; the letters are quoted in Russian. Open it locally with `open data/letters/landing/index.html`, or copy the folder to any static server.

- **Intro.** What the “Letter to a Soldier” campaign is, and three numbers: children's letters, soldiers' replies, school posts.
- **Method** (collapsed). The steps from the photos to the checked text; the hand check is still to come.
- **Gallery.** Two horizontal strips: 50 random readable children's letters (one per post) and 50 soldiers' replies. Each photo has faces blurred by the detector of the interface (`app/faces.py`) and is shown with an English translation of its checked fragments (`data/letters/all/gallery_en.json`); a click opens the photo with the translation and the Russian text. The page has no links to the original VK photos.
- **Word cloud.** Lemmas of children's letters without function words and names (pymorphy3), translated into English (`landing/words_en.py`); the size of a word is the number of letters that use it, its colour is its part of speech. Under the cloud: the 24 most frequent words with the share of letters and, on click, 3 example sentences from different posts (for ambiguous words such as мир only sentences with the right sense, `WORD_SENSE`).
- **Emotions.** For each emotion, the share of children's letters that name it, with 3 example sentences from letters with this emotion, preferring complete first-person sentences, so that a feeling ascribed to the soldier is not shown as the child's own.

Examples of words and emotions are shown in English first, with the Russian original under it; the word is highlighted in both. Their translations are in `data/letters/all/translations_en.json`.

`landing/textutil.py` masks names, surnames and patronymics as `[имя]` with pymorphy3. A capitalised word is masked when it is a name, a surname or a patronymic, or when it is unknown and does not start a sentence. Its capitalised neighbours are masked too. Some names may remain, and names are often visible on the photos themselves.

```bash
.venv/bin/python letters/landing/build.py   # ~1 min; gallery photos are downloaded once
```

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
├── verify.py        checked fragments: agreement of two readings, piles of letters dropped
├── clean.py         removing repetitions of a looping VLM from the transcripts
├── emotions.py      genre (letter / essay / other) and emotions the authors of letters name (LLM + posts_emotions/parse_emotions.py)
├── clip_filter.py   CLIP "letter with text" score for all photos of posts about letters; pile score
├── landing/
│   ├── build.py     static landing page: gallery, word cloud, emotions (data/letters/landing/)
│   ├── textutil.py  name masking, lemmas for the word cloud, example sentences
│   ├── words_en.py  English glosses of the lemmas for the word cloud
│   └── style.css
├── posts_emotions/
│   ├── emotions.ipynb       children's emotions in school posts of formats 1–2 (Google Colab)
│   └── parse_emotions.py    parsing of the model answers; also used by emotions.py
├── colab/
│   └── emotions.ipynb   LLM answers for emotions.py in Google Colab (parsed with --reparse --answers)
└── slurm/
    ├── pilot.sh         job for Hábrók: sample + CLIP + VLM
    ├── clip_filter.sh   job for Hábrók: clip_filter.py (CPU)
    ├── emotions.sh      job for Hábrók: clean.py + emotions.py
    ├── fragments.sh     job for Hábrók: three readings (whole, top, bottom) + verify.py
    └── transcribe.sh    job for Hábrók: VLM on a ready sample
```

## Status

Code written. Tested locally: the sample (300 photos; 20 of 20 test links still download), the answer parser, and the review page and evaluation on fake labels. The CLIP and VLM steps have not run yet: they need Hábrók.
