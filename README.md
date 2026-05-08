# PaperMind

A multi-agent AI system that generates structured literature reviews. Submit a research topic and PaperMind fetches relevant academic papers, extracts structured claims from each abstract, synthesises them into a coherent review, and iteratively improves the draft until a quality threshold is met.

---

## Architecture

```mermaid
flowchart LR
    A[User] -->|topic| B[POST /synthesise]
    B -->|job_id| A
    B --> C[Background Task]
    C --> D[Retriever\nSemantic Scholar API]
    D -->|list of papers| E[Reader\nGemini — extracts claims]
    E -->|list of PaperClaims| F[Synthesiser\nGemini — writes review]
    F -->|draft| G[Critic\nGemini — scores 0–1]
    G -->|score ≥ 0.8 or 3 iterations| H[Redis\nstores final draft]
    G -->|score < 0.8| F
    A -->|job_id| I[GET /results/job_id]
    I -->|status + draft| A
```

---

## Getting Started

### Run locally

```bash
git clone https://github.com/your-username/papermind.git
cd papermind

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env  # add your API keys

python main.py
```

### Run with Docker

```bash
docker-compose up --build
```

This starts the FastAPI app on `http://localhost:8000` and Redis on port `6379`.

### Environment variables

| Variable | Description |
|---|---|
| `GEMINI_API_KEY` | Google AI Studio API key |
| `SEMANTIC_SCHOLAR_API_KEY` | Semantic Scholar API key |
| `REDIS_URL` | Redis connection URL (default: `redis://localhost:6379`) |

---

## Benchmark Results

Evaluated on 5 fixed landmark transformer papers. Results are reproducible — benchmark uses hardcoded papers, not live API results.

| Metric | Result |
|---|---|
| Claim Recall | 5/5 (100%) |
| Critic Score | 0.91 / 1.00 |
| Iterations to converge | 1 |

All 5 paper claims were present in the final draft. The Critic accepted the draft on the first pass with a score of 0.91, above the 0.8 quality threshold.

> **Note on recall methodology:** Claim recall is measured via keyword substring matching — distinctive words from each extracted claim are checked against the final draft. This is a conservative metric; semantic similarity scoring would likely yield equal or higher recall.

---

