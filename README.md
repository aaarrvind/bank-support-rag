# Bank Support RAG Assistant

A customer-support assistant for a digital bank that answers questions **only** from help-centre articles, cites its sources, and says "I don't know" when the docs don't cover something. Ships with an evaluation harness that measures retrieval quality, answer accuracy and hallucination rate.

> The included corpus describes **Northstar Bank, a fictional bank**, so the project runs out of the box. See [PLAN.md](PLAN.md) Milestone 1 to swap in real public help-centre content.

## Architecture

```
            ingest (offline)                                  query (online)
 data/raw/*.md ─► chunk by heading ─► embed (bge-small) ─► ChromaDB
                                                              │
 user question ─► embed query ─► top-k similar chunks ◄───────┘
                                        │
                                        ▼
                     Claude (system prompt: answer only from sources,
                             cite [doc-id], abstain if not covered)
                                        │
                                        ▼
                     FastAPI /chat ─► { answer, citations, sources, latency }
```

| Piece | Choice | Why |
|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` via fastembed | Runs locally on CPU, no PyTorch, free |
| Vector DB | ChromaDB (persistent, local) | Zero setup; swap for pgvector/Qdrant later |
| LLM | Claude (`claude-opus-5-5`, effort `low`) | Strong instruction following for grounding; set `LLM_MODEL` to change |
| API | FastAPI | Typed request/response models, auto docs at `/docs` |
| Eval | JSONL test set + LLM judge with structured output | Separate retrieval and generation metrics |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
ant auth login            # or set ANTHROPIC_API_KEY in .env

python -m app.ingest --reset          # build the index (downloads the embedding model once)
uvicorn app.main:app --reload         # http://localhost:8000/docs
```

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"question": "I lost my card, what should I do?"}' | python -m json.tool
```

Endpoints:
- `GET /health`: index size
- `POST /search` `{query, k}`: retrieval only, no LLM call (no credentials needed)
- `POST /chat` `{question, k}`: grounded answer with citations

## Evaluation

```bash
python -m eval.run_eval              # retrieval metrics only (free)
python -m eval.run_eval --with-llm   # + answer accuracy, hallucination rate (calls Claude)
```

| Metric | Meaning |
|---|---|
| hit@k | Answerable questions where a relevant article is in the top k |
| MRR | Mean reciprocal rank of the first relevant article |
| answer_accuracy | Answerable questions the judge marks correct vs the reference answer |
| hallucination_rate | Non-abstaining answers with at least one claim not supported by retrieved sources |
| abstention_accuracy | Unanswerable questions where the assistant correctly declined |
| citation_rate | Non-abstaining answers that cite at least one source |

Results are written to `eval/results/<timestamp>.json` with per-question verdicts.

### Results

_Fill this in as you work through PLAN.md (Milestones 6 and 7)._

| Run | Change | hit@4 | MRR | Accuracy | Hallucination | Abstention |
|---|---|---|---|---|---|---|
| baseline | starter code | | | | | |

## Tests

```bash
pytest -q
```

Tests run offline (`EMBEDDING_BACKEND=hash`, Claude stubbed), so they work in CI without secrets.

## Project layout

```
app/
  config.py      settings from env / .env
  chunking.py    load markdown, split by heading, overlap long sections
  embeddings.py  fastembed (real) and hash (offline test) backends
  store.py       ChromaDB wrapper: add chunks, cosine search
  ingest.py      CLI: docs -> chunks -> vectors
  generator.py   prompt, Claude call, citation extraction, refusal handling
  main.py        FastAPI app
eval/
  questions.jsonl  36 questions: factual, numeric, procedure, safety, partial, unanswerable
  run_eval.py      retrieval + generation metrics, LLM judge
data/raw/          sample help-centre articles (fictional bank)
tests/             offline unit and API tests
PLAN.md            step-by-step build plan
```

## Next steps / production considerations

Hybrid search (BM25 + vectors), reranking, PII masking in logs and prompts, conversation memory, scheduled re-ingestion, tracing, and a human-handoff path for fraud and complaints. See [PLAN.md](PLAN.md).
