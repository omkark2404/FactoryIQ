# FactoryIQ: AI Manufacturing Intelligence (prototype)

FactoryIQ is a portfolio prototype that combines three pieces behind one
FastAPI backend: factory-telemetry risk scoring (scikit-learn), visual
anomaly detection on production-line images (PyTorch), and retrieval of
standard operating procedures with a local RAG pipeline (FAISS +
SentenceTransformers, optional Gemini synthesis).

It is a demonstration system built on synthetic/public data — not a deployed
factory product, and its numbers below do not establish real-world
performance.

## Architecture

```mermaid
graph TD
    A[User / Frontend] -->|API Request| B(FastAPI Backend)
    B --> C{ML Routers}
    C -->|Images| D[PyTorch CV Model]
    C -->|Sensor Data| E[Scikit-Learn Risk Model]
    C -->|Queries| F[RAG FAISS Vector Store]
    F --> G[Gemini LLM Synthesis]
```

## Data

- **Visual anomaly**: public [MVTec AD dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad) (not committed; see `docs/dataset.md`).
- **Telemetry risk**: `production_data.csv` is **fully synthetic**, randomly
  generated for demonstration. It does not reflect real factory data.
- **SOP documents**: synthetic mock-ups written for this prototype.

## Evaluation — read with the caveats

- **Telemetry risk model**: precision/recall/F1 of 1.0 on a held-out slice of
  the *synthetic* telemetry data (`scripts/evaluate.py`). A perfect score on
  randomly generated data shows the pipeline runs end to end; it is not
  evidence about real machines.
- **Vision anomaly model**: **not evaluated**. No AUROC/F1 is claimed; an
  earlier version of this README quoted simulated figures, which have been
  removed. `scripts/evaluate.py` now reports `not_evaluated` until a real
  MVTec test-split evaluation is run.
- **RAG pipeline**: retrieves a document for both of the 2 sample SOP
  questions in `scripts/evaluate.py`. That is a smoke check, not a measured
  retrieval benchmark.

## Setup & execution

### 1. Environment configuration

```bash
cp .env.example .env
# Add your GEMINI_API_KEY inside .env (optional; needed only for LLM synthesis)
```

### 2. Run with Docker (recommended)

```bash
docker build -t factory-iq .
docker run -p 8000:8000 --env-file .env factory-iq
```

### 3. Run locally

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Then open the dashboard served by the backend, or use the API docs at
`http://localhost:8000/docs`.

## Tests

```bash
pytest tests/
ruff check .
```

CI (`.github/workflows/ci.yml`) runs lint, format check and the test suite on
Python 3.12.

## Limitations

- Synthetic telemetry and SOP data; no real factory integration.
- Vision model is not benchmarked (see above).
- Single-process prototype: no authentication or multi-user isolation.

## License

MIT — see [LICENSE](LICENSE).
