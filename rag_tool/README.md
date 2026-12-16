# RAG tool

Question answering over reports of Russian educational institutions on war-related events: a retrieval-augmented tool for researchers and journalists. This is the thesis project. Proposal: [`docs`](docs/thesis_proposal.pdf).

The tool answers three kinds of requests:

- **quantitative** ("How many schools held war-related events in 2025?") are turned into SQL over the event table;
- **qualitative** ("How do teachers explain the reasons for the 'special military operation' to children?") are answered from the most relevant posts, with citations;
- **photo** queries are answered with CLIP search over the photos of the posts.

A router chooses one or more of these strategies for each question and extracts filters (year, institution type, region…). Photo search (Experiment 3) is also the Machine Learning course project and lives in [`photo_search/`](photo_search/README.md).

## Research question

Which architecture of a retrieval-augmented tool best answers questions about war propaganda in Russian educational institutions, based on the reports these institutions publish on VK?

### Experiment 1: quantitative questions

Does a hybrid approach with SQL templates and an LLM fallback give more accurate answers than SQL written entirely by the LLM?

| Approach | What happens |
|---|---|
| 1. LLM-written SQL | The LLM writes the SQL from the question, the table description and a few example queries; the query runs read-only |
| 2. Templates with fallback | The router picks a pre-written template (counts, trends over time, comparisons by format or age) and the LLM fills in the parameters; if no template fits, the LLM writes the SQL as in approach 1 |

Metric: share of correct answers against reference numbers computed by direct SQL.

### Experiment 2: qualitative questions

Which better bridges the gap between users' questions and the language of the posts: rewriting the query with HyDE or verifying the retrieved candidates with an LLM?

| Approach | What happens |
|---|---|
| A. Baseline | The question is turned into a vector; the 15–20 closest posts are retrieved with the router's filters |
| B. HyDE | The LLM writes several hypothetical posts; their vectors are averaged into the query vector |
| C. Candidate verification | The LLM checks the baseline's candidates and keeps and re-ranks only the relevant ones |

Metric: relevance of the retrieved posts against hand-labelled relevant posts.

### Experiment 3: photo search

Does rewriting the query into visual descriptions, alone or combined with verification by a vision-language model, improve retrieval over an off-the-shelf CLIP? See [`photo_search/README.md`](photo_search/README.md).

### Answer generation

Answers to qualitative questions use only the retrieved posts, cite them, and refuse when there is no evidence. Measured: validity of citations and the share of correct refusals on unanswerable questions.

## Data

The final event dataset (`data/events/final/events.csv.gz`, 992k events, and `publics.csv` with institution type and region) built by the pipeline in [`scripts/`](../scripts), loaded into PostgreSQL tables `events` and `event_publics` by `scripts/database/load_final.py`; photo embeddings go to table `photos` (`scripts/database/load_embeddings.py`), post text embeddings to `post_embeddings` (`scripts/database/load_post_embeddings.py`). See [`data/README.md`](../data/README.md).

## Structure (parts not yet written are marked *planned*)

```
rag_tool/
├── README.md
├── docs/               proposals, photo search report and evaluation
├── questions/          planned: test set: quantitative, qualitative and unanswerable questions with reference answers
├── router.py           planned: strategies (SQL, text search, photo search) and filters
├── sql/                planned: Experiment 1: LLM-written SQL, templates with fallback
├── text_search/        Experiment 2: post embeddings (bge-m3), baseline retrieval; HyDE and verification planned (see text_search/README.md)
├── photo_search/       Experiment 3: CLIP photo search (ML course project)
├── letters/            transcribing letters to soldiers from photos (VLM); pilot (see letters/README.md)
├── answer.py           planned: answer generation with citations and refusals
├── evaluate.py         planned: metrics for Experiments 1–2 and answer generation
├── notebooks/          planned: error analysis
└── app/                interface: photo search, dashboard hidden for now (see app/README.md); faces are blurred
```

## Status

Interface (`app/`): photo search with approaches A, B and C (C after B, by a button); approaches B and C work only in the Space (Ollama); the dashboard is hidden for now. Faces are blurred (`app/faces.py`). Text search (`text_search/`): post embedding pipeline and baseline retrieval written and tested on 300 posts; next: the full run on Hábrók and loading into `post_embeddings`, then the test set of questions. Letters (`letters/`): pilot of transcribing letters to soldiers from photos written; next: the run on Hábrók and hand labelling.
