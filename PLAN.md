# Build plan: bank support RAG assistant

Target: about 2 weekends (roughly 16 to 20 hours). Each milestone has a goal, tasks, a "done when" check, and what you should be able to explain in an interview. The starter code already gives you a working version of Milestones 0 to 4 and the scaffolding for 5 and 6. Your job is to **understand it, break it, measure it and improve it**. That is what makes it a portfolio project rather than a tutorial copy.

Tip: keep a `NOTES.md` as you go. Every time you change something, write down what you changed, why, and what the eval said. That log becomes your README "Results" section and your interview stories.

---

## Weekend 1: a working, grounded assistant

### Milestone 0: Setup (1 hour)
**Goal:** run everything end to end on your machine.
- Create a GitHub repo, copy the starter in, make a first commit.
- `make install`, then `ant auth login` (or put `ANTHROPIC_API_KEY` in `.env`).
- `make ingest`, `make serve`, open http://localhost:8000/docs and try `/search` and `/chat`.
- `make test`.

**Done when:** `/chat` answers "How do I freeze my card?" with a citation.
**Explain:** what each of the five files in `app/` does, in one sentence each.

### Milestone 1: Your corpus (2 to 3 hours)
**Goal:** replace or extend the fictional sample docs with real public help-centre content.
- Pick a bank or fintech whose help centre is public (Revolut, Monzo, Wise, Starling...). Read their terms and robots.txt first; for a portfolio, saving 20 to 40 articles by hand or with a polite script is fine. Keep the `Source:` URL line at the top of each file.
- Save each article as `data/raw/<slug>.md` (title as `# H1`, sections as `## H2`).
- Update the bank name in `SYSTEM_PROMPT` (`app/generator.py`).
- Keep the fictional docs in a separate folder if you want a fully reproducible demo.

**Done when:** `python -m app.ingest --reset` indexes your real corpus.
**Explain:** why you store the source URL with every chunk (citations, freshness, audits).

### Milestone 2: Chunking and embeddings (2 to 3 hours)
**Goal:** understand what goes into the vector DB.
- Read `app/chunking.py`. Print the chunks for one article and look at them. Are any useless (too short, just a heading)? Are any too long and mixing topics?
- Read `app/embeddings.py` and `app/store.py`. Note why queries and passages are embedded differently with bge models.
- Use `/search` to find 3 queries that retrieve the wrong article. Save them; they become eval questions.

**Done when:** you can explain each field stored in Chroma and why the chunk text starts with "Title > Section".
**Explain:** cosine similarity, why chunk size is a trade-off (precision vs context), what HNSW is at a high level.

### Milestone 3: Grounded generation (2 hours)
**Goal:** make the model answer only from sources, and say "I don't know" otherwise.
- Read `SYSTEM_PROMPT` and `Generator.answer`. Ask questions the docs don't cover (mortgages, crypto, a competitor's fees) and check it abstains.
- Try to make it hallucinate (leading questions, "my friend said the fee is £1, right?"). Note what works.
- Tighten the prompt for any failure you find. Keep the old prompt so you can compare in the eval.

**Done when:** 5 out-of-scope questions all get a polite "I don't have that information".
**Explain:** why citations matter in a regulated setting, and why invented citation ids are dropped in `extract_citations`.

### Milestone 4: API polish (1 to 2 hours)
**Goal:** a service you'd be comfortable showing an engineer.
- Add request logging (question, retrieved doc ids, latency, tokens). Never log card numbers: add a tiny regex that masks 12 to 19 digit numbers in logs and in the prompt.
- Add a `Dockerfile` and a `docker compose up` path.
- Optional: stream the answer with Server-Sent Events.

**Done when:** `docker compose up` gives you a working `/docs` page.

---

## Weekend 2: measure, improve, present

### Milestone 5: Build the eval set (2 to 3 hours)
**Goal:** a test set you trust more than your gut.
- `eval/questions.jsonl` has 36 starter questions for the sample corpus. Rewrite it for your real corpus: aim for 40 to 60 questions.
- Mix: easy factual, numeric (fees, limits, days), step-by-step procedures, paraphrased / slangy wording, multi-hop (needs two articles), partially answerable, unanswerable, and safety (scam calls, someone pasting a card number).
- Write reference answers yourself from the docs. Mark `relevant_docs` for each answerable question.

**Done when:** every category has at least 4 questions.
**Explain:** why you need unanswerable questions to measure hallucination at all.

### Milestone 6: Baseline metrics (1 to 2 hours)
**Goal:** a first numbers table.
- `make eval-retrieval` (free): hit@k and MRR.
- `make eval` (calls Claude): answer accuracy, hallucination rate, abstention accuracy, citation rate, latency, tokens.
- Read 10 judge verdicts by hand. Do you agree with the judge? Write down the agreement rate. This is the step most people skip, and interviewers notice.

**Done when:** a baseline table is in `NOTES.md`, with the judge agreement number.
**Explain:** retrieval failure vs generation failure, and how the two metric layers tell them apart. Limits of LLM-as-judge.

### Milestone 7: Improve with experiments (3 to 4 hours)
**Goal:** 2 or 3 changes, each measured against the baseline. Pick from:
- **Chunking:** try `CHUNK_MAX_CHARS` of 400 / 800 / 1500. Plot hit@k.
- **Hybrid search:** add BM25 (e.g. `rank_bm25`) and combine with vector scores using reciprocal rank fusion. Exact terms like "SWIFT", "CHAPS" and "APP scam" often benefit.
- **Reranking:** retrieve top 20, rerank with a cross-encoder (fastembed has rerankers), keep top 4.
- **Query rewriting:** have the model rewrite slangy questions into help-centre language before retrieval.
- **k:** does more context help accuracy, or just cost and latency?
- **Prompt:** your Milestone 3 prompt changes vs the original.

**Done when:** a results table shows each change, its metrics, and whether you kept it.
**Explain:** one change that did *not* help, and why you think so. Interviewers love this.

### Milestone 8: Present it (2 hours)
- README: architecture diagram, results table, what you'd do next in production.
- A 2 minute demo (Loom or GIF) of asking questions, including one it correctly refuses.
- Optional tiny UI: Streamlit or a single HTML page calling `/chat`.
- Optional: GitHub Actions running `pytest` and the retrieval eval on every push (both run offline with `EMBEDDING_BACKEND=hash`).

---

## Stretch ideas (if you have time, or for project 2)
- Guardrails: classify intent first (fraud, complaint, card lost) and route urgent ones to "freeze your card now" plus human handoff.
- Conversation memory: multi-turn chat with follow-up questions ("and on Premium?").
- Freshness: re-ingest on a schedule, detect changed articles by hash, re-embed only those.
- Observability: OpenTelemetry traces per request.
- Cost table: tokens per answer x price, cost per 1,000 conversations.

## Talking points this project gives you
- Designing a RAG pipeline end to end and the trade-offs at each step.
- Measuring an LLM system: offline eval set, retrieval vs generation metrics, hallucination rate, LLM-as-judge plus human spot checks.
- Safety in financial services: grounding, abstention, citations, PII masking, never asking for credentials.
- Iterating with evidence: "I changed X, hit@4 went from A to B, accuracy from C to D, I kept / reverted it."
