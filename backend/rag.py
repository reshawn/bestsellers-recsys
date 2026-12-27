"""Standalone hybrid catalog retriever (NumPy cosine + BM25Okapi + RRF).

No LangChain or external vector database is used. Dense embeddings are expected
to be precomputed offline (e.g., Qwen3-Embedding-4B saved as a ``float16`` or
``float32`` ``.npy`` matrix aligned row-for-row with a ``book_ids`` array).

RAM footprint (~15,000 catalog books, 2,560-dim Qwen3-Embedding-4B vectors):
  - Dense matrix stored as ``float16``: ~76.8 MB (15,000 * 2,560 * 2 bytes).
    Stored as ``float32``: ~153.6 MB. This module keeps the loaded dtype in
    memory and casts to ``float32`` only for dot-product scoring.
  - Aligned ``book_ids`` array (``int64``): ~0.12 MB.
  - ``BM25Okapi`` index over catalog text fields: ~25-50 MB depending on
    description length.
  - Total steady-state RAM: ~100-130 MB (``float16``) or ~180-205 MB
    (``float32``).

Graceful degradation during local tests or missing GCS artifacts:
  - If ``embeddings_path`` or its aligned ``book_ids`` file is missing (or
    their lengths do not match), dense retrieval is disabled automatically and
    ``search_catalog`` falls back to BM25 + exact SQLite metadata filtering.
  - No mismatched lightweight encoder (such as ``all-MiniLM-L6-v2``) is ever
    loaded to query Qwen3-Embedding-4B vectors. If ``query_embedding`` is
    omitted and no matching ``query_encoder`` is explicitly provided, dense
    scoring is skipped rather than mixing vector spaces.
  - If ``bm25_path`` is missing, a lightweight ``BM25Okapi`` index is built in
    memory from SQLite at startup.
"""

from __future__ import annotations

from contextlib import closing
from functools import lru_cache
import json
import logging
import os
import pickle
import re
import sqlite3
from pathlib import Path
from typing import Any, Callable

import numpy as np
from rank_bm25 import BM25Okapi

try:
    from .build_db import ALLOWED_COLUMNS
    from .db import SUMMARY_SQL_COLUMNS, _parse_mood_dict, connect_ro, get_db_path, parse_mood_params
except ImportError:
    from build_db import ALLOWED_COLUMNS
    from db import SUMMARY_SQL_COLUMNS, _parse_mood_dict, connect_ro, get_db_path, parse_mood_params

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\w+")
_DEFAULT_RRF_K = 60
_DEFAULT_POOL_SIZE = 30
_BM25_TEXT_COLUMNS = (
    "title",
    "first_author",
    "category",
    "cat8_single",
    "cat100_single",
    "description",
    "subject_list",
    "genre_names_list",
    "mood_weights_json",
    "writing_style",
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer matching the evaluation notebook."""
    return _TOKEN_RE.findall(str(text).lower())


def _load_book_ids(path: Path) -> np.ndarray:
    """Load a 1D array of integer book IDs from ``.npy`` or ``.json``."""
    if path.suffix == ".npy":
        ids = np.load(path, allow_pickle=False)
        return ids.astype(np.int64).reshape(-1)
    if path.suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return np.asarray([int(x) for x in raw], dtype=np.int64)
    raise ValueError(f"Unsupported book_ids file format: {path.suffix!r}")


def _resolve_book_ids_path(
    embeddings_path: Path, book_ids_path: Path | None
) -> Path | None:
    if book_ids_path is not None:
        return Path(book_ids_path)
    for candidate in (
        embeddings_path.with_name("book_ids.npy"),
        embeddings_path.with_name("book_ids.json"),
    ):
        if candidate.exists():
            return candidate
    return None


def _build_bm25_from_sqlite(conn: sqlite3.Connection) -> tuple[list[int], BM25Okapi]:
    """Build an in-memory BM25Okapi index from catalog rows in SQLite."""
    cols = ", ".join(_BM25_TEXT_COLUMNS)
    rows = conn.execute(
        f"SELECT hpl_index, {cols} FROM books ORDER BY hpl_index ASC"
    ).fetchall()
    book_ids: list[int] = []
    corpus: list[list[str]] = []
    for row in rows:
        book_ids.append(int(row[0]))
        parts = [str(val) for val in row[1:] if val]
        corpus.append(tokenize(" ".join(parts)))
    if not corpus:
        return [], None  # type: ignore[return-value]
    return book_ids, BM25Okapi(corpus)


def _filter_book_ids(
    conn: sqlite3.Connection, filters: dict[str, Any] | None
) -> set[int] | None:
    """Return exact-match ``hpl_index`` set for metadata filters, or None if unfiltered."""
    if not filters:
        return None

    where_clauses: list[str] = []
    params: list[Any] = []

    for field, value in filters.items():
        if value is None or value == "":
            continue
        if field == "moods":
            mood_list = value if isinstance(value, (list, tuple, set)) else [str(value)]
            unique_moods = parse_mood_params([str(m) for m in mood_list])
            if unique_moods:
                placeholders = ", ".join("?" for _ in unique_moods)
                where_clauses.append(
                    f"b.hpl_index IN ("
                    f"SELECT hpl_index FROM book_moods "
                    f"WHERE mood IN ({placeholders}) "
                    f"GROUP BY hpl_index HAVING COUNT(DISTINCT mood) = ?"
                    f")"
                )
                params.extend(unique_moods)
                params.append(len(unique_moods))
            continue
        if field == "valence_min":
            where_clauses.append("b.valence >= ?")
            params.append(float(value))
            continue
        if field == "valence_max":
            where_clauses.append("b.valence <= ?")
            params.append(float(value))
            continue
        if field == "arousal_min":
            where_clauses.append("b.arousal >= ?")
            params.append(float(value))
            continue
        if field == "arousal_max":
            where_clauses.append("b.arousal <= ?")
            params.append(float(value))
            continue

        col = ALLOWED_COLUMNS.get(field)
        if not col:
            raise ValueError(f"Invalid filter column: {field!r}")
        where_clauses.append(f"b.{col} = ?")
        params.append(value)

    if not where_clauses:
        return None

    sql = f"SELECT b.hpl_index FROM books b WHERE {' AND '.join(where_clauses)}"
    rows = conn.execute(sql, params).fetchall()
    return {int(r[0]) for r in rows}


def _fetch_books_by_ids(
    conn: sqlite3.Connection, book_ids: list[int]
) -> dict[int, dict[str, Any]]:
    """Fetch summary catalog rows (plus description) keyed by ``hpl_index``."""
    if not book_ids:
        return {}
    placeholders = ", ".join("?" for _ in book_ids)
    cols = ", ".join(f"b.{c}" for c in (*SUMMARY_SQL_COLUMNS, "cat100_single", "description"))
    rows = conn.execute(
        f"SELECT {cols}, b.mood_weights_json FROM books b "
        f"WHERE b.hpl_index IN ({placeholders})",
        book_ids,
    ).fetchall()
    out: dict[int, dict[str, Any]] = {}
    for row in rows:
        item = dict(row)
        item["mood_weights"] = _parse_mood_dict(item.pop("mood_weights_json", None))
        out[int(item["hpl_index"])] = item
    return out


class CatalogRetriever:
    """Hybrid dense-cosine + BM25Okapi + RRF retriever backed by read-only SQLite."""

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        embeddings_path: Path | str | None = None,
        book_ids_path: Path | str | None = None,
        bm25_path: Path | str | None = None,
        rrf_k: int = _DEFAULT_RRF_K,
        pool_size: int = _DEFAULT_POOL_SIZE,
        query_encoder: Callable[[str], np.ndarray] | None = None,
    ) -> None:
        self.db_path = Path(db_path or get_db_path())
        self.rrf_k = rrf_k
        self.pool_size = pool_size
        # Only set when caller explicitly supplies an encoder in the SAME vector space.
        self._query_encoder = query_encoder

        self._embeddings: np.ndarray | None = None
        self._emb_norms: np.ndarray | None = None
        self._emb_book_ids: np.ndarray | None = None
        self._emb_id_to_row: dict[int, int] = {}

        self._bm25: BM25Okapi | None = None
        self._bm25_book_ids: list[int] = []
        self._bm25_id_to_row: dict[int, int] = {}

        emb_val = embeddings_path or os.environ.get("RAG_EMBEDDINGS_PATH", "").strip()
        ids_val = book_ids_path or os.environ.get("RAG_BOOK_IDS_PATH", "").strip()
        bm25_val = bm25_path or os.environ.get("RAG_BM25_PATH", "").strip()

        self._load_embeddings(
            Path(emb_val) if emb_val else None,
            Path(ids_val) if ids_val else None,
        )
        self._load_or_build_bm25(Path(bm25_val) if bm25_val else None)

    @property
    def has_embeddings(self) -> bool:
        return self._embeddings is not None and self._emb_book_ids is not None

    @property
    def embedding_dim(self) -> int | None:
        if self._embeddings is None:
            return None
        return int(self._embeddings.shape[1])

    def _load_embeddings(
        self, embeddings_path: Path | None, book_ids_path: Path | None
    ) -> None:
        if embeddings_path is None:
            return
        emb_path = Path(embeddings_path)
        if not emb_path.exists():
            logger.warning("Embeddings file missing at %s; falling back to BM25.", emb_path)
            return

        ids_path = _resolve_book_ids_path(emb_path, book_ids_path)
        if ids_path is None or not ids_path.exists():
            logger.warning(
                "Aligned book_ids file missing for %s; disabling dense retrieval.",
                emb_path,
            )
            return

        matrix = np.load(emb_path, allow_pickle=False)
        book_ids = _load_book_ids(ids_path)
        if matrix.ndim != 2 or len(book_ids) != matrix.shape[0]:
            logger.warning(
                "Embeddings shape %s misaligned with %d book_ids; disabling dense retrieval.",
                matrix.shape,
                len(book_ids),
            )
            return

        # Keep float16 on-disk dtype to halve RAM footprint; precompute float32 norms once.
        if matrix.dtype not in (np.float16, np.float32):
            matrix = matrix.astype(np.float32)
        self._embeddings = matrix
        self._emb_norms = np.linalg.norm(matrix.astype(np.float32), axis=1)
        self._emb_book_ids = book_ids
        self._emb_id_to_row = {int(bid): idx for idx, bid in enumerate(book_ids)}

    def _load_or_build_bm25(self, bm25_path: Path | None) -> None:
        if bm25_path is not None and Path(bm25_path).exists():
            with Path(bm25_path).open("rb") as f:
                payload = pickle.load(f)
            self._bm25_book_ids = [int(x) for x in payload["book_ids"]]
            self._bm25 = payload["bm25"]
        else:
            if bm25_path is not None:
                logger.warning(
                    "BM25 index missing at %s; building in memory from SQLite.",
                    bm25_path,
                )
            if not self.db_path.exists():
                logger.warning("Catalog DB missing at %s; BM25 unavailable.", self.db_path)
                return
            with closing(connect_ro(self.db_path)) as conn:
                self._bm25_book_ids, self._bm25 = _build_bm25_from_sqlite(conn)

        self._bm25_id_to_row = {
            bid: idx for idx, bid in enumerate(self._bm25_book_ids)
        }

    def _score_dense(
        self, query_vec: np.ndarray, allowed_ids: set[int] | None, pool: int
    ) -> tuple[dict[int, float], list[int]]:
        assert self._embeddings is not None and self._emb_norms is not None
        assert self._emb_book_ids is not None

        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if q.shape[0] != self._embeddings.shape[1]:
            raise ValueError(
                f"query_embedding dim {q.shape[0]} does not match "
                f"index dim {self._embeddings.shape[1]}"
            )
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return {}, []
        q_unit = q / q_norm

        if allowed_ids is None:
            row_idxs = np.arange(self._embeddings.shape[0], dtype=np.int64)
        else:
            rows = [self._emb_id_to_row[bid] for bid in allowed_ids if bid in self._emb_id_to_row]
            if not rows:
                return {}, []
            row_idxs = np.asarray(rows, dtype=np.int64)

        sub_mat = self._embeddings[row_idxs].astype(np.float32)
        sub_norms = self._emb_norms[row_idxs]
        dots = sub_mat @ q_unit
        sims = np.where(sub_norms > 0.0, dots / np.maximum(sub_norms, 1e-12), 0.0)
        cand_ids = self._emb_book_ids[row_idxs]

        # Deterministic tie-breaking: descending similarity, then ascending book_id.
        order = np.lexsort((cand_ids, -sims))[:pool]
        scores = {int(cand_ids[i]): float(sims[i]) for i in order}
        ranked = [int(cand_ids[i]) for i in order]
        return scores, ranked

    def _score_bm25(
        self, query: str, allowed_ids: set[int] | None, pool: int
    ) -> tuple[dict[int, float], list[int]]:
        if self._bm25 is None:
            return {}, []
        tokens = tokenize(query)
        if not tokens:
            return {}, []

        raw_scores = np.asarray(self._bm25.get_scores(tokens), dtype=np.float32)
        if allowed_ids is None:
            row_idxs = np.arange(len(self._bm25_book_ids), dtype=np.int64)
        else:
            rows = [self._bm25_id_to_row[bid] for bid in allowed_ids if bid in self._bm25_id_to_row]
            if not rows:
                return {}, []
            row_idxs = np.asarray(rows, dtype=np.int64)

        # Keep only positive BM25 matches (matches notebook behavior).
        sub_scores = raw_scores[row_idxs]
        pos_mask = sub_scores > 0.0
        if not np.any(pos_mask):
            return {}, []

        pos_rows = row_idxs[pos_mask]
        pos_scores = sub_scores[pos_mask]
        pos_ids = np.asarray([self._bm25_book_ids[int(r)] for r in pos_rows], dtype=np.int64)

        # Deterministic tie-breaking: descending score, then ascending book_id.
        order = np.lexsort((pos_ids, -pos_scores))[:pool]
        scores = {int(pos_ids[i]): float(pos_scores[i]) for i in order}
        ranked = [int(pos_ids[i]) for i in order]
        return scores, ranked

    def search_catalog(
        self,
        query: str,
        query_embedding: np.ndarray | None = None,
        filters: dict[str, Any] | None = None,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        """Retrieve up to ``top_k`` books via cosine + BM25 + RRF with optional SQLite filters.

        If ``query_embedding`` is ``None`` and no matching ``query_encoder`` was
        configured at init, falls back cleanly to BM25 + exact SQLite filtering.
        """
        if top_k <= 0 or not self.db_path.exists():
            return []

        with closing(connect_ro(self.db_path)) as conn:
            allowed_ids = _filter_book_ids(conn, filters)
            if allowed_ids is not None and not allowed_ids:
                return []

            pool = max(self.pool_size, top_k)
            q_vec = query_embedding
            if q_vec is None and self._query_encoder is not None and self.has_embeddings:
                q_vec = self._query_encoder(query)

            dense_scores: dict[int, float] = {}
            dense_ranked: list[int] = []
            if q_vec is not None and self.has_embeddings:
                dense_scores, dense_ranked = self._score_dense(q_vec, allowed_ids, pool)

            bm25_scores, bm25_ranked = self._score_bm25(query, allowed_ids, pool)

            rrf_scores: dict[int, float] = {}
            for rank, bid in enumerate(dense_ranked, start=1):
                rrf_scores[bid] = rrf_scores.get(bid, 0.0) + 1.0 / (self.rrf_k + rank)
            for rank, bid in enumerate(bm25_ranked, start=1):
                rrf_scores[bid] = rrf_scores.get(bid, 0.0) + 1.0 / (self.rrf_k + rank)

            if dense_ranked and bm25_ranked:
                mode = "hybrid"
            elif dense_ranked:
                mode = "dense"
            elif bm25_ranked:
                mode = "bm25"
            else:
                mode = "filter"

            if rrf_scores:
                # Deterministic tie-breaking: descending RRF score, ascending book_id.
                selected_ids = sorted(
                    rrf_scores, key=lambda bid: (-rrf_scores[bid], bid)
                )[:top_k]
            elif allowed_ids is not None:
                selected_ids = sorted(allowed_ids)[:top_k]
            else:
                return []

            books = _fetch_books_by_ids(conn, selected_ids)

        results: list[dict[str, Any]] = []
        for bid in selected_ids:
            book = books.get(bid)
            if book is None:
                continue
            book["rrf_score"] = rrf_scores.get(bid, 0.0)
            book["dense_score"] = dense_scores.get(bid)
            book["bm25_score"] = bm25_scores.get(bid)
            book["retrieval_mode"] = mode
            results.append(book)
        return results


@lru_cache(maxsize=1)
def get_retriever() -> CatalogRetriever:
    """Return a process-level CatalogRetriever singleton."""
    return CatalogRetriever()


def search_books_hybrid(query: str, top_k: int = 8) -> list[dict[str, Any]]:
    """Run catalog search via the process-level CatalogRetriever singleton."""
    return get_retriever().search_catalog(query, top_k=top_k)