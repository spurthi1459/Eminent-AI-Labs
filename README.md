Got everything. Here's the full README:

---

**`README.md`**

```markdown
# Eminent AI Labs — Practical Assessment

## Repo Structure

```
Eminent-AI-Labs/
├── p1_ml_pipeline/
│   ├── pipeline.py
│   ├── memo.md
│   └── requirements.txt
├── p2_fastapi/
│   ├── main.py
│   ├── processor.py
│   ├── models.py
│   ├── log_config.py
│   ├── sample_logs.csv
│   ├── requirements.txt
│   └── Dockerfile
├── p3_rag/
│   ├── main.py
│   ├── rag_pipeline.py
│   ├── hr_policy.txt
│   ├── faiss_index/
│   ├── requirements.txt
│   └── Dockerfile
├── docker-compose.yml
└── .env
```

---

## Problem 1 — Core ML: Predictive Maintenance Pipeline

### Setup

```bash
cd p1_ml_pipeline
pip install -r requirements.txt
```

### Run

```bash
python pipeline.py
```

### What it does

- Generates a synthetic dataset of 100,000 sensor readings with 0.5%
  machine failure rate using `make_classification`
- Builds two separate sklearn pipelines:
  - **Random Forest** — uses `class_weight='balanced'` + SMOTE
    oversampling
  - **XGBoost** — uses `scale_pos_weight=199` (no SMOTE to avoid
    double-compensating for imbalance)
- Evaluates both models using PR-AUC and F2-Score
- Selects the best model by PR-AUC
- Applies cost-sensitive threshold adjustment
  (Cost FN = 100x Cost FP → threshold = 0.0099)
- Saves PR curve to `pr_curve.png`

### Output

```
Random Forest PR-AUC : 0.7527
XGBoost PR-AUC       : 0.8205
Selected Model       : XGBoost
```

See `memo.md` for full metric selection rationale and threshold
adjustment explanation.

---

## Problem 2 — FastAPI Log Analyzer

### Setup

```bash
cd p2_fastapi
pip install -r requirements.txt
```

### Run

```bash
uvicorn main:app --reload
```

### Test via Swagger

Open `http://127.0.0.1:8000/docs`

- POST `/analyze-logs` — upload a `.csv` log file
- Returns flagged users with amount > 10,000

### Sample CSV format

```
INFO,user1,100
ERROR,user2,15000
ERROR,user3,abc
```

### Expected response

```json
{
  "flagged_users": [
    {"user": "user2", "amount": 15000.0, "status": "flagged"}
  ],
  "count": 1
}
```

### Key design decisions

- Generator-based file reading — O(1) space vs O(n) for legacy
  `readlines()` approach. Critical for 50GB+ log files.
- `asyncio.to_thread` offloads blocking file I/O from the async
  event loop
- Robust error handling for malformed lines and invalid amounts

---

## Problem 3 — RAG HR Policy Assistant

### Setup

```bash
cd p3_rag
pip install -r requirements.txt
```

Add a `.env` file in `p3_rag/`:

```
GROQ_API_KEY=your_groq_api_key_here
```

### Run

```bash
uvicorn main:app
```

Note: Use without `--reload` — the `--reload` flag causes WatchFiles
to interrupt queries when FAISS writes to disk.

### Test via Swagger

Open `http://127.0.0.1:8000/docs`

- POST `/ask-hr` — accepts a question, returns answer + sources

### Sample request

```json
{
  "question": "How many days of maternity leave am I entitled to?"
}
```

### Sample response

```json
{
  "answer": "You are entitled to 180 calendar days of fully paid maternity leave.",
  "sources": [
    {"section": "Maternity Leave", "score": 0.4215},
    {"section": "Paternity Leave", "score": 0.8106},
    {"section": "Annual Leave", "score": 0.9619}
  ]
}
```

### Key design decisions

- FAISS used instead of ChromaDB due to incompatibility between
  `langchain-chroma==1.1.0` and `chromadb==1.5.9` on Windows
- Section-aware chunking via `(?m)^##` regex split — each chunk
  tagged with its policy section name as metadata
- Confidence guardrail — if top L2 distance exceeds 1.5, fallback
  response returned instead of passing low-quality context to LLM
- LLM: Groq `llama-3.1-8b-instant` via LangChain

---

## Docker — Running Both Services Together

### Prerequisites

- Docker Desktop installed and running
- `.env` file at root level with `GROQ_API_KEY`

### Run

```bash
cd D:\Projects\Eminent-AI-Labs
docker-compose up --build
```

### Services

| Service | URL |
|---|---|
| P2 Log Analyzer | http://localhost:8000/docs |
| P3 HR Assistant | http://localhost:8001/docs |

### Stop

```bash
docker-compose down
```

---

## Production Debugging

### Scenario

In production, the RAG system hallucinated when users asked about
Maternity Leave — the retriever was fetching Sick Leave chunks
instead, causing the LLM to generate incorrect answers confidently.

### Root Cause

Maternity Leave and Sick Leave chunks shared overlapping
medical/absence vocabulary. The embedding model assigned high
similarity scores to Sick Leave chunks for Maternity Leave queries
because both sections used words like "illness", "recovery",
"days", and "leave".

### Step-by-Step Debug Strategy

**Step 1 — Evaluate retrieval quality**

Log retrieved chunks and their L2 distance scores for every query:

```python
for doc, score in results:
    logger.info(
        f"Retrieved: {doc.metadata.get('section')} "
        f"| L2 score: {score:.4f}"
    )
```

If the wrong section appears at the top, the retriever is the
problem — not the LLM.

**Step 2 — Fix chunking strategy**

Switch from character-based splitting to section-aware splitting.
Split on `## ` headers so each chunk stays within its own policy
section and never mixes content across sections:

```python
sections = re.split(r"(?m)^## ", text)
```

Tag each chunk with its section name as metadata so retrieval
can be audited and filtered.

**Step 3 — Ensure semantically distinct section content**

Rewrite overlapping sections to use distinct vocabulary. Maternity
Leave should focus on childbirth and newborn care language. Sick
Leave should focus on illness and medical treatment language.
Avoid shared phrases like "recovery days" across both sections.

**Step 4 — Add confidence guardrail**

If the top retrieved chunk has an L2 distance above the threshold,
return a fallback response instead of passing poor context to
the LLM:

```python
CONFIDENCE_THRESHOLD = 1.5  # L2 distance

if top_score > CONFIDENCE_THRESHOLD:
    return {
        "answer": "I don't have enough information to answer this confidently.",
        "sources": []
    }
```

**Step 5 — Add metadata filtering**

Detect the topic from the question and filter retrieval by section
tag to prevent cross-section contamination:

```python
results = vectorstore.similarity_search_with_score(
    question,
    k=3,
    filter={"section": "Maternity Leave"}
)
```

This ensures the retriever only fetches chunks from the correct
policy section even when vocabulary overlaps.
```

---
