# cv-orange

FastAPI backend service.

## Requirements
- Python 3.11+
- Poetry 1.8+

## Setup
```bash
poetry install
cp .env.example .env
```

## Run
```bash
poetry run uvicorn app.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

## Test
```bash
poetry run pytest
```

## Lint
```bash
poetry run ruff check .
poetry run ruff format .
```

## Project Layout
See `CLAUDE.md` for full conventions.
