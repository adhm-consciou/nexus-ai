# NexusAI — Enterprise AI Intelligence Platform

A production-oriented AI platform, built incrementally. This repository is
being built in phases. **Phase 1 (current)** sets up only the local FastAPI
foundation: project structure, configuration management, and
health/readiness endpoints. Later phases will add document ingestion, RAG,
Docker, Azure deployment, Kubernetes, MLOps, and LLMOps.

## Project Structure

```
nexus-ai/
├── src/
│   ├── api/
│   │   ├── main.py          # FastAPI app entrypoint
│   │   └── routers/
│   │       └── health.py    # health & readiness endpoints
│   └── core/
│       └── config.py        # Pydantic settings
├── tests/
│   └── test_health.py       # tests for health endpoints
├── data/                    # local data directory (git-ignored contents)
├── docs/                    # project documentation
├── requirements.txt
├── .env.example
└── .gitignore
```

## Prerequisites

- Python 3.12

## Setup

### 1. Create a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure environment variables

```powershell
copy .env.example .env
```

The defaults in `.env.example` are sufficient for local development — no
values need to be changed for Phase 1.

## Running the API

From the project root:

```powershell
uvicorn src.api.main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

- Liveness check: `GET http://127.0.0.1:8000/api/v1/health`
- Readiness check: `GET http://127.0.0.1:8000/api/v1/health/ready`
- Interactive docs: `http://127.0.0.1:8000/docs`

## Running Tests

From the project root:

```powershell
pytest -v
```

## Current Scope (Phase 1)

- FastAPI application skeleton
- Pydantic-based settings management
- `/api/v1/health` and `/api/v1/health/ready` endpoints
- Unit tests for both endpoints

Explicitly **not** included yet (planned for later phases): Docker,
Kubernetes, Azure deployment, databases, Redis, Celery, Qdrant, RAG,
authentication, MLOps, and LLMOps.
