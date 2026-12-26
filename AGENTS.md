# AGENTS.md

Project guidance for **bestsellers-recsys** — an NYT bestsellers catalog explorer and book recommender system.

## Architecture

- **`frontend/`**: React (JavaScript `.jsx`, no TypeScript) + Vite + TanStack Table v9 (`useTable` and `tableFeatures`).
- **`backend/`**: Python FastAPI service, source-deployed to Google Cloud Run via `requirements.txt` and `Procfile`.
- **`jobs/`**: Weekly catalog update script (rebuilds SQLite DB, search/RAG indexes, and uploads artifacts to GCS).
- Existing research notebooks (`notebooks/`), `llm-tasks/`, and raw CSVs are reference artifacts — **do not modify existing notebooks**.

## Data Layer

- Primary catalog source: `llm-tasks/data/hydrogen_evaluation_and_generation/df_hydrogen_prepared.csv` (~13,511 rows, 24 columns; ~15k-row NYT bestsellers catalog).
- Compiled into a **read-only SQLite database** for fast table filtering, sorting, and pagination.
- **RAG**: Flat-file vector embeddings + BM25 index (no external vector DB).
- **Recommendations**: CPU-only SASRec inference.
- Large data files, SQLite snapshots, embeddings, and model weights live in **Google Cloud Storage (GCS)** — never commit them directly to Git.

## LLM & Auth

- **LLM**: Claude Haiku 5.5 (`claude-haiku-5-5`) with prompt caching and tool calling.
- **Auth**: Firebase Auth (anonymous-first with Google Sign-In account linking).
- **Persistence**: Firestore write-only storage for user records and chat transcripts (no history UI in v1).

## Design

- Sleek, minimalist, light theme.
- Primary title font: **Montserrat**.
- Routes:
  - `/` — Full-screen chat interface (home route).
  - `/table` — Interactive bestsellers catalog table.

## Code Standards

- Write lightweight, concise, and extremely readable code.
- Prefer flat modules, small single-purpose functions, clear variable names, and brief comments explaining non-obvious logic.
- Avoid unnecessary abstractions, heavy frameworks (no LangChain, no Redux, no TypeScript), and unrequested boilerplate.

## Testing Rules

- Backend/Jobs tests live in `backend/tests/` and `jobs/tests/`, run with `pytest` (plain functions + fixtures, no nose-style setup/teardown). Keep `pytest==9.2.0` and `httpx==0.28.1` in `backend/requirements-dev.txt`, never in `backend/requirements.txt`.
- Pin `fastapi` to an exact or narrow minor version (Python 3.11+) in `backend/requirements.txt`.
- Frontend tests use `vitest` (`environment: 'jsdom'`, `globals: true`, `setupFiles` importing `@testing-library/jest-dom/vitest`) + `@testing-library/react` + `@testing-library/user-event`, run via `npm test` (`vitest run`).
- All tests must run offline using synthetic fixtures and mocks (zero live Anthropic API calls, zero live Firestore/GCS writes).
- Run the relevant test command after every code edit and resolve failures before finishing.
