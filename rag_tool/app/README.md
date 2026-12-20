# Interface

Streamlit interface of the thesis tool, in Russian and English (switch above the page title). Long filter values wrap onto a second line instead of being cut off (CSS in `STYLE`, `common.py`). The photo search page has filters in the sidebar: period, institution type, region and event format. Format 6 (concerts, 2.6% of events) is too small to show on its own: the interface counts it as format 8 "Other" in the filter, the dashboard (a post with both counts once) and the post captions (`FORMAT_SHOWN_AS` in `i18n.py`); the database keeps the original codes. Institution types are shown as they are in the database, each on its own (decided 2026-12-20 for the whole project): school, kindergarten, school with kindergarten, school-affiliated group, kindergarten-affiliated group, college, university (`вуз`); names in `TYPES_RU` / `TYPES_EN` in `i18n.py`.

Translations live in `i18n.py`. Database values (institution types, regions) stay in Russian, and only their labels are translated. Post texts and public names are not translated. In English, occupied territories of Ukraine get their Ukrainian names with a note (e.g. `Donetsk Oblast (occupied, "DPR")`), not the names of the Russian administrative units. The occupied parts of Donetsk, Luhansk, Zaporizhzhia and Kherson oblasts (`HIDDEN_REGIONS` in `common.py`: 305 publics, 4.5k posts) are not shown anywhere in the interface (filter, dashboard, search); they stay in the data. Crimea and Sevastopol are shown with a short name and the note "(annexed)", short enough for the sidebar (`ANNEXED` in `i18n.py`).

- **Photo search**: a query in Russian or English → closest photos (Experiment 3; `photo_search/search/search.py`), one best photo per post, posts by descending similarity, 30 at a time with a "Show more" button; posts whose best photo is below the similarity cutoff (`SIM_MIN` in `search.py`: 0.25 for A, 0.24 for B) are not shown. Each post shows its date, institution type, region, formats, similarity and text; the public's name and the link to the post on VK are not shown. By default the query is searched as is (approach A, ~2 s). The switch "More accurate results" turns on approach B: a language model rewrites the query into Russian and English photo descriptions, shown in a folded block above the results (~10 s). B needs Ollama, so it works only in the Space; locally the search falls back to A with a warning. After a search with B the button "Select photos" (explanation and expected time in its tooltip) appears in the query block, next to "Search", and runs approach C (`photo_search/search/verify.py`): the vision-language model looks at the best photo of each of the first 30 posts (~3.5 min, 5–8 s per photo) and says whether it shows what the query asks for, with a progress bar and the time left. Matching posts then come first, by the model's probability; rejected ones are folded below; posts beyond the first 30 are not shown, and a button returns to the full results of B. C was made a step after B rather than a third switch because it is B plus verification and takes minutes: the user first sees the results of B and then decides whether to wait.
- **Dashboard** (hidden for now: `app.py` does not show it, `dashboard_view.py` is kept): totals (events, publics, regions), events per month, share of events among all posts of the publics (`posts_monthly`), formats per month, institution types, top 20 regions, and a monthly table.

**Faces are blurred** (`faces.py`). The server downloads each photo from VK, blurs the faces and sends only the result to the browser; the original link is not in the page. If a photo cannot be downloaded or checked, it is not shown. EXIF data is dropped. The detector is YuNet (OpenCV, MIT license, `models/face_detection_yunet_2023mar.onnx`, 0.2 MB) at 1280 px with a low threshold (0.3), since an extra blurred spot is better than a missed face. Large uncertain detections (at least 12% of the long side, score below 0.6) must be confirmed at 640 px.

Detectors compared on 2026-12-03 on 359 photos (110 from the C benchmark, the rest random) against SCRFD-10g (score ≥ 0.6, 2,044 faces, no hand labels): YuNet at 1280 px covers 2,020 (98.8%), with the confirmation rule 2,019 (98.8%); by face height: below 24 px 1,103/1,118, 24–80 px 805/814, from 80 px 111/112. The rule cuts large false spots from 71 to 13. It was chosen on the same photos. The misses checked by eye (those of at least 16 px) were mostly drawings, old portraits and backs of heads, plus a few real faces (profiles, bent heads, partly hidden faces). Speed on a Mac M1: YuNet 73 ms per photo at 1280 px, SCRFD-10g 724 ms, CenterFace 211 ms. Faces in portraits and posters are blurred too, also those of the dead soldiers on "hero desks".

## Run

```bash
rag_tool/app/run.sh                                  # http://localhost:8501
DB_HOST=localhost DB_PORT=5433 rag_tool/app/run.sh   # through an SSH tunnel to the database
```

`run.sh` binds Streamlit to `localhost` only, so it is not reachable from the local network, and turns off Streamlit's usage statistics. The query model (`data/models/metaclip2-h378-text/`: `.venv/bin/hf download daritalan/metaclip2-h378-text --local-dir data/models/metaclip2-h378-text`, or rebuild with `photo_search/search/text_encoder.py export`) loads once at start, in ~15 s. A search takes ~1 s to encode the query plus 0.5–4 s in the database. The database connection is opened once and reopened if it drops.

## Online: public Hugging Face Space

The interface also runs in the public Space `daritalan/vk-schools` (https://huggingface.co/spaces/daritalan/vk-schools) (Docker, CPU Upgrade: 8 vCPU, 32 GB, $0.03/h; it sleeps after 1 h without visitors and is not billed while asleep; the first visit after sleep waits for the start). It is public since 2026-12-07 (the author's decision): faces are blurred, the detector misses ~1% of them, and the interface has no links to the posts. Any visitor can wake the Space, so the sleep timer is what caps the bill (at most ~$0.72 a day if it never sleeps); `deploy.py` restores the timer if it was changed. Space secrets (database credentials) are not visible to visitors.

```bash
.venv/bin/python rag_tool/app/space/deploy.py push      # create the Space if needed, set secrets, upload code
.venv/bin/python rag_tool/app/space/deploy.py status
.venv/bin/python rag_tool/app/space/deploy.py pause     # stop billing until restarted by hand
```

The Space connects to the database as the read-only role `app_reader` over SSL (`APP_DB_*` from `.env` become Space secrets). Outside the server, the database accepts only this role. On Linux CPU the query model runs in fp32 (x86 CPUs are slow in fp16); on the Mac it stays fp16.

| File in `space/` | What it does |
|---|---|
| `serve.py` | runs `streamlit run` in a process that starts loading the query model at once, so the first visitor after a start does not wait for it |
| `start.sh` | starts Ollama and, after downloading its model, `llama-server` for C (256 image tokens per photo, port 8081), preloads the model of B and rewrites one query so the shared part of the prompt is cached; with the Space variable `REWRITE_SELFTEST=1` writes the similarity profile of A and B to the logs, with `REWRITE_BENCH=1` runs `rewrite_benchmark.py` (speed of B per model), with `VERIFY_BENCH=1` runs `verify.py --bench` (speed and verdicts of C); then Streamlit |
| `Dockerfile` | image: Ollama with `qwen3-vl:4b-instruct` (approach B, `LLM_THREADS=8`), llama.cpp `llama-server` (approach C; its model, the Qwen3-VL-4B GGUF, ~3.2 GB, is downloaded at start by `start.sh`: with it in the image, pushing the image ran out of memory on the HF builder), Python 3.11, CPU torch, OpenCV for face blurring (its own layer after the weights, so that the heavy layers stay cached), query model weights (downloaded from the HF model repo `daritalan/metaclip2-h378-text` at build: a Space repo holds at most 1 GB), Streamlit on port 8501 |
| `requirements.txt` | pinned packages of the image |
| `card.md` | Space card (becomes its `README.md`) |
| `deploy.py` | creates and updates the Space |

## Files

| File | What it does |
|---|---|
| `app.py` | entry point: sidebar filters and the photo search page |
| `faces.py` | face blurring: YuNet detector (`models/`), mosaic over each face, photos served only after it |
| `common.py` | database connection, language switch and filters, chart colors |
| `i18n.py` | Russian and English strings, names of formats, institution types and regions |
| `search_view.py` | photo search page |
| `dashboard_view.py` | dashboard page (hidden for now); queries over `events`, `event_publics`, `posts_monthly` (cached for 1 h) |
| `run.sh` | local launch |
