# Eminent AI Labs — Practical Assessment

This repository contains solutions for the Eminent AI Labs Practical Assessment:

1. **Problem 1** — Predictive Maintenance ML Pipeline
2. **Problem 2** — FastAPI Log Analyzer
3. **Problem 3** — RAG-Based HR Policy Assistant

---

## Repository Structure

```text
Eminent-AI-Labs/
├── p1_ml_pipeline/
│   ├── pipeline.py
│   ├── memo.md
│   ├── pr_curve.png
│   └── requirements.txt
│
├── p2_fastapi/
│   ├── main.py
│   ├── processor.py
│   ├── models.py
│   ├── log_config.py
│   ├── sample_logs.csv
│   ├── requirements.txt
│   ├── Dockerfile
│   └── README.md
│
├── p3_rag/
│   ├── main.py
│   ├── rag_pipeline.py
│   ├── hr_policy.txt
│   ├── requirements.txt
│   └── Dockerfile
│
├── docker-compose.yml
└── README.md
```

---

## Problem 1 — Predictive Maintenance Pipeline

### Setup

```bash
cd p1_ml_pipeline
pip install -r requirements.txt
```

### Run

```bash
python pipeline.py
```

### Features

* Synthetic dataset generation (100,000 records)
* Severe class imbalance simulation (0.5% failures)
* Random Forest with SMOTE oversampling
* XGBoost with scale_pos_weight handling
* PR-AUC and F2-score evaluation
* Cost-sensitive threshold optimization
* Precision-Recall curve generation

### Output

```text
Random Forest PR-AUC : 0.7527
XGBoost PR-AUC       : 0.8205
Selected Model       : XGBoost
```

See `memo.md` for metric selection rationale and threshold tuning details.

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

### API Documentation

Open:

```text
http://127.0.0.1:8000/docs
```

### Endpoint

**POST /analyze-logs**

Uploads a CSV log file and identifies suspicious transactions.

### Sample Input

```csv
INFO,user1,100
ERROR,user2,15000
ERROR,user3,abc
```

### Sample Response

```json
{
  "flagged_users": [
    {
      "user": "user2",
      "amount": 15000.0,
      "status": "flagged"
    }
  ],
  "count": 1
}
```

### Design Highlights

* Generator-based processing for memory efficiency
* Async file handling using `asyncio.to_thread`
* Robust malformed-record handling
* Structured logging support
* Scalable architecture for large log files

---

## Problem 3 — RAG HR Policy Assistant

### Setup

```bash
cd p3_rag
pip install -r requirements.txt
```

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### Run

```bash
uvicorn main:app
```

### API Documentation

Open:

```text
http://127.0.0.1:8001/docs
```

### Endpoint

**POST /ask-hr**

Returns policy-grounded HR answers.

### Sample Request

```json
{
  "question": "How many days of maternity leave am I entitled to?"
}
```

### Sample Response

```json
{
  "answer": "You are entitled to 180 calendar days of fully paid maternity leave.",
  "sources": [
    {
      "section": "Maternity Leave",
      "score": 0.4215
    }
  ]
}
```

### Design Highlights

* FAISS-based vector retrieval
* LangChain integration
* Groq Llama 3.1 8B Instant model
* Section-aware chunking strategy
* Metadata-driven retrieval
* Confidence threshold guardrails
* Hallucination mitigation

---

## Docker Deployment

### Prerequisites

* Docker Desktop
* Valid Groq API Key

### Start Services

```bash
docker-compose up --build
```

### Services

| Service              | URL                        |
| -------------------- | -------------------------- |
| FastAPI Log Analyzer | http://localhost:8000/docs |
| HR Policy Assistant  | http://localhost:8001/docs |

### Stop Services

```bash
docker-compose down
```

---

## Production Debugging Scenario

### Problem

Users reported incorrect maternity leave answers due to retrieval of semantically similar sick leave content.

### Root Cause

Embedding similarity caused overlap between maternity leave and sick leave sections because of shared terminology around leave duration and recovery.

### Resolution Strategy

1. Audit retrieved chunks and similarity scores.
2. Switch to section-aware chunking.
3. Attach section metadata to chunks.
4. Introduce confidence thresholds.
5. Apply metadata-based retrieval filtering.
6. Return fallback responses for low-confidence retrievals.

### Example Guardrail

```python
CONFIDENCE_THRESHOLD = 1.5

if top_score > CONFIDENCE_THRESHOLD:
    return {
        "answer": "I don't have enough information to answer this confidently.",
        "sources": []
    }
```

---

## Video Demonstration

https://www.loom.com/share/680701d61b6248eda65b58a6ef950105
