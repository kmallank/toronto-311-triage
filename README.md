# Toronto 311 Triage

Residents describe a city problem in plain words; agents classify it, detect
duplicates, flag safety risks, and route it to the right City division.

**Status: Phase 1 done — RAG intake agent + evaluation.**
Later phases: LangGraph multi-agent flow (duplicates, safety, routing), Streamlit UI.

## How Phase 1 works

```
complaint ──► retrieve top-5 request types ──► LLM picks ONE by number ──► IntakeResult
              (MiniLM embeddings + ChromaDB)    (Anthropic/OpenAI/Ollama)   (pydantic)
```

1. **Catalogue** (`data/catalog.json`): the 60 highest-volume *problem* request
   types from the City's 2025 open data, each with its division, yearly volume,
   a plain-language description and 3 resident-style example phrasings.
2. **Retrieval** (`src/triage/vectorstore.py`): each entry's name + description +
   examples is embedded with `all-MiniLM-L6-v2` and stored in a persistent
   ChromaDB collection; `retrieve(query, k)` returns the closest types.
3. **Intake agent** (`src/triage/intake.py`): the LLM sees the complaint and the
   5 numbered candidates and returns `{choice, confidence, reason, clarifying_question}`.
   The output is validated with pydantic; the division is looked up from the catalogue.

### Design choices
| Choice | Why |
|---|---|
| LLM answers with a **candidate number**, not a name | It can't invent a category: anything outside 1..5 fails validation and is retried once. |
| Validate, retry once, then **fall back** to the top retrieval hit with confidence 0 | The system never crashes on a bad LLM reply, and the fallback is flagged as unsure. |
| `division` comes from our data, not the LLM | Facts the LLM doesn't need to decide shouldn't depend on it. |
| Embed resident-style examples, not just City labels | Residents say "my bin lid snapped", not "Residential Bin Lid Damaged". |
| Prompt-based JSON + pydantic instead of each provider's native structured output | One code path that behaves the same on Anthropic, OpenAI and Ollama. |
| Ollama via its OpenAI-compatible endpoint | Two client code paths instead of three. |
| Excluded transactional types (bin size swaps, publication requests, water on/off) | They're service requests, not problems to triage (see `EXCLUDED` in `build_catalog.py`). |
| Plain functions now, LangGraph in Phase 2 | With one agent a graph adds nothing; `retrieve` and `classify` become nodes later. |

### Data quirks handled (`build_catalog.py`)
- The CSV is **Windows-1252**, not UTF-8.
- The division `Environment, Climate & Forestry` contains an **unquoted comma**,
  so ~36k rows have 10 fields instead of 9.
- "Amplified or Musical Instrument Noise" and "Amplified Sound or Instrument Sound"
  are the same request under two codes, so they're merged.

## Setup

```bash
python3.11 -m venv .venv
# optional: CPU-only torch is much smaller than the default CUDA build
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[dev]"
cp .env.example .env      # set LLM_PROVIDER and the matching API key
```

Data: download **`sr2025.zip`** from
[311 Service Requests – Customer Initiated](https://open.toronto.ca/dataset/311-service-requests-customer-initiated/)
and unzip it into `data/raw/` (gives `SR2025.csv`). Multiple years work too; volume is averaged per year.
You only need it to rebuild the catalogue; `data/catalog.json` is committed.

## Commands

| What | Command |
|---|---|
| Rebuild catalogue from CSV (keeps existing descriptions) | `make catalog` |
| Fill in missing descriptions with the LLM | `.venv/bin/python -m triage.describe_catalog` |
| Build the vector index | `make index` |
| Classify one complaint | `make run Q="water bubbling up near the school"` |
| …without an LLM | `.venv/bin/python -m triage.cli --retrieval-only "..."` |
| Run the evaluation | `make eval` (or `.venv/bin/python eval/run_eval.py --no-llm`) |
| Tests | `make test` |

## Evaluation

`eval/complaints.jsonl` has 151 synthetic, labelled complaints covering all 60
types. They include typos, vague and angry wording, 13 non-English complaints,
and 20 calm, polite-sounding but dangerous ones (`hazard: true`). These were
written separately from the catalogue examples, and `tests/test_data.py`
checks that none is a near-copy of one.

Metrics: **top-1/top-3/top-5** accuracy on the request type, **division**
accuracy (whether the complaint reached the right department), plus the same
split by hazard and non-English subsets, and the most common confusions.
Results go to `eval/results/`.

Results so far (no LLM run yet: see the note below):

| system | top-1 | top-3 | top-5 | division | hazard top-1 | non-English top-1 |
|---|---|---|---|---|---|---|
| keyword baseline | 55.0% | 76.8% | 81.5% | 76.8% | 60.0% | 7.7% |
| retrieval only | 69.5% | 87.4% | 90.7% | 87.4% | 75.0% | 7.7% |
| RAG agent | *run `make eval` with an API key* | | | | | |

Takeaways:
- Embedding retrieval beats keyword matching by ~15 points top-1.
- Retrieval top-5 (90.7%) is the **ceiling** for the agent, because the LLM can only
  pick from those 5 candidates.
- **Non-English is broken at the retrieval step.** For 11 of 13 non-English
  complaints, the right type isn't even in the top 5, because `all-MiniLM-L6-v2`
  is English-only. Fix candidates: a multilingual embedder
  (`paraphrase-multilingual-MiniLM-L12-v2`), or have the LLM translate/rewrite
  the complaint before retrieval.

> The catalogue descriptions/examples and the eval complaints are **LLM-generated**
> (`generated: true, reviewed: false` in the catalogue) and need a human review pass.

## Layout
```
src/triage/   config, catalog, build_catalog, describe_catalog, vectorstore,
              build_index, llm, intake, baseline, cli
data/         catalog.json (committed), raw/ (CSV, ignored), chroma/ (index, ignored)
eval/         complaints.jsonl, run_eval.py, results/
tests/        retrieval, schema/agent guard rails, data + leakage checks
```
