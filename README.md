<div align="center">
  <h1>
    <img
      src="frontend/public/archive-scout-scroll-horizontal.svg"
      alt=""
      width="30"
      height="30"
      align="absmiddle"
    />&nbsp;&nbsp;ARCHIVE SCOUT
  </h1>
  <p>Book and knowledge discovery powered by hybrid search and sequential recommendation.</p>

  <p>
    <a href="https://archivescout.org">Chat</a> ·
    <a href="https://archivescout.org/table">Catalog</a>
  </p>
</div>

```text
Archive Scout
└── 📚 NYT Bestsellers Recommender (1931–2025)
    ├── ~14,000 indexed records with mood, pace, valence, and arousal metadata
    ├── Hybrid search: Dense vector embeddings (all-MiniLM-L6-v2) + BM25Okapi + RRF
    ├── Sequential recommendation: CPU-only SASRec (ONNX Runtime, Trained with Qwen3-Embedding-4B)
    └── Grounded chat assistant: Claude Haiku 5.5 with tool calling
```

---

## Overview

**Archive Scout** is generally focused on targeted and aimless knowledge discovery. Its initial release features the **1931–2025 New York Times Bestsellers** dataset enriched with structured categories, mood weights, pacing metrics, valence/arousal scores, descriptions, and author metadata. Cronjobs for maintaining an up-to-date catalog and model will be added at a later date.

The associated paper, for which the code and experiments can also be found in this repo, is: [include paper here when possible]

The features of the deployed app are:

- **Catalog (`/table`):** Interactive TanStack Table over the read-only SQLite database (`catalog.db`) with SQLite FTS5 keyword search, relevance ranking, column sorting, filters (genre, multi-select moods, perceived pace, plot pace), pagination, and expandable row detail cards.
- **Chat (`/`):** Grounded conversational discovery powered by `claude-haiku-5-5` with adaptive thinking, prompt caching, a 3-tool-call budget per turn, and up to 5 displayed book cards:
  - `search_books_hybrid` — Dense cosine similarity (`sentence-transformers/all-MiniLM-L6-v2` embeddings) fused with in-memory `BM25Okapi` via Reciprocal Rank Fusion (RRF).
  - `query_catalog_sql` — Allowlisted SQLite metadata filters and group-by aggregations.
  - `recommend_with_sasrec` — CPU-executed ONNX Runtime SASRec sequential recommender triggered when the user provides one or more book titles.
- **Authentication & Quotas:** Anonymous-first browsing and limited guest chat (5 messages/day per UID; 20/day per hashed IP bucket) via Firebase Authentication, with Google and Email/Password sign-in unlocking 25 messages/day. User profiles and chat transcripts are written server-side to Firestore (write-only in v1; refreshing clears the active chat view).

---

## Architecture

| Layer | Technology | Role |
| --- | --- | --- |
| **Frontend** | React 19, Vite 6, React Router 7, TanStack Table 9, Firebase JS SDK 13, `react-markdown` | Static SPA deployed on Firebase Hosting |
| **Backend** | Python 3.12, FastAPI, Uvicorn (`--workers 1`) | REST API and tool orchestrator on Google Cloud Run |
| **Retrieval & ML** | SQLite FTS5, `rank-bm25`, `sentence-transformers/all-MiniLM-L6-v2` (offline cache), PyTorch CPU, ONNX Runtime | Embedded catalog queries, hybrid RAG, and SASRec inference |
| **LLM** | Anthropic SDK (`claude-haiku-5-5`) | Grounded tool-calling chat with adaptive thinking |
| **Auth & Storage** | Firebase Authentication, Cloud Firestore (`firebase-admin`) | Token verification, quota enforcement, write-only logging |
| **Secrets** | Google Cloud Secret Manager | `ANTHROPIC_API_KEY` and `IP_HASH_SALT` injection |

---

## Repository Structure

```text
.
├── backend/
│   ├── artifacts/
│   │   ├── book_embeddings_384.npy        # Dense MiniLM embeddings (production)
│   │   ├── book_ids.npy                   # Aligned integer catalog IDs
│   │   ├── sasrec_id_map.json             # Title/ID token map for SASRec
│   │   ├── sasrec_metadata_only.onnx      # ONNX graph
│   │   └── sasrec_metadata_only.onnx.data # External ONNX weights
│   ├── tests/                             # Pytest suite and effort evaluation
│   ├── auth_store.py                      # Firebase token verification, quotas, Firestore logging
│   ├── build_db.py                        # CSV-to-SQLite builder & shared schema constants
│   ├── catalog.db                         # Prebuilt read-only SQLite + FTS5 catalog
│   ├── db.py                              # Read-only SQLite query and aggregation helpers
│   ├── llm.py                             # Claude Haiku 5.5 orchestration and tool dispatch
│   ├── main.py                            # FastAPI entry point and endpoints
│   ├── rag.py                             # Hybrid dense + BM25 + RRF retriever
│   ├── recommender.py                     # CPU ONNX SASRec recommender
│   ├── requirements.txt
│   └── requirements-dev.txt
└── frontend/
    ├── public/
    │   └── archive-scout-scroll-horizontal.svg
    ├── src/
    │   ├── components/                    # TopNav, SignInModal, BookDetailCard, ChatBookCard
    │   ├── config/                        # Route and link configuration (api.js, links.js)
    │   ├── context/                       # AuthContext (Anonymous, Google, Email/Password)
    │   ├── pages/                         # ChatPage, TablePage, and Vitest specs
    │   ├── styles/                        # theme.css
    │   ├── App.jsx
    │   ├── firebase.js
    │   └── main.jsx
    ├── index.html
    ├── package.json
    └── vite.config.js

The remaining files and directories are those of the associated paper.
```

---

## Local Development

### Backend

```bash
cd backend
pip install -r requirements.txt -r requirements-dev.txt
uvicorn main:app --host 0.0.0.0 --port 8080 --reload
```

Required environment variables (via local `.env` or shell export):

- `ANTHROPIC_API_KEY`
- `IP_HASH_SALT`
- `CATALOG_DB_PATH` (default: `backend/catalog.db`)
- `RAG_EMBEDDINGS_PATH` (e.g., `artifacts/book_embeddings_384.npy`)
- `RAG_BOOK_IDS_PATH` (e.g., `artifacts/book_ids.npy`)
- `SASREC_MODEL_PATH` (default: `artifacts/sasrec_metadata_only.onnx`)
- `SASREC_ID_MAP_PATH` (default: `artifacts/sasrec_id_map.json`)
- `ALLOWED_ORIGINS` (default: `http://localhost:5173,http://127.0.0.1:5173`)

### Frontend

```bash
cd frontend
npm ci
npm run dev
```

Vite proxies `/api/*` requests to `http://localhost:8080` during development. Configure public build-time settings via `VITE_API_BASE_URL` (production only), `VITE_FIREBASE_*`, `VITE_TABLE_ROUTE`, `VITE_BUY_ME_A_COFFEE_URL`, `VITE_ACADEMIC_PAPER_URL`, and `VITE_NOTION_PROMPTS_URL`.

### Tests

```bash
# Backend
cd backend && pytest

# Frontend
cd frontend && npm test
```

---

## Deployment Summary

- **Backend:** Source-deployed to Google Cloud Run (`--source backend`) with Hugging Face weights (`sentence-transformers/all-MiniLM-L6-v2`) preloaded at build time into `/opt/hf_cache` and offline mode enabled (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
- **Frontend:** Built with `npm run build` and deployed to Firebase Hosting (`frontend/dist`), calling the Cloud Run HTTPS URL directly via `VITE_API_BASE_URL`.
- **Database Rules:** `firestore.rules` denies all direct client reads and writes; all Firestore operations run through the FastAPI backend via `firebase-admin`.
