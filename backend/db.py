"""Read-only SQLite query helpers for the bestsellers catalog."""

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

try:
    from .build_db import ALLOWED_COLUMNS, ALLOWED_MOODS, DEFAULT_DB_PATH, SORTABLE_COLUMNS
except ImportError:
    from build_db import ALLOWED_COLUMNS, ALLOWED_MOODS, DEFAULT_DB_PATH, SORTABLE_COLUMNS

SUMMARY_SQL_COLUMNS = (
    "hpl_index",
    "title",
    "first_author",
    "category",
    "cat8_single",
    "perceived_pace",
    "plot_pace",
    "valence",
    "arousal",
    "first_list_appearance",
)

SUMMARY_COLUMNS = (*SUMMARY_SQL_COLUMNS, "mood_weights")

JSON_FIELDS = (
    "subject_list",
    "genre_names_list",
    "place_list",
    "time_list",
    "person_list",
    "cat8_multi_json",
    "cat100_multi_json",
    "mood_weights_json",
)

MAX_PAGE_SIZE = 100
RELEVANCE_SORT = "relevance"
VALID_SORT_BY: frozenset[str] = SORTABLE_COLUMNS | {RELEVANCE_SORT}
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def get_db_path() -> Path:
    return Path(os.environ.get("CATALOG_DB_PATH", DEFAULT_DB_PATH))


def connect_ro(db_path: Path | None = None) -> sqlite3.Connection:
    """Open the catalog SQLite database in read-only mode."""
    path = Path(db_path or get_db_path()).resolve()
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _fts_query(raw: str) -> str:
    """Quote word tokens for FTS5 MATCH; prefix-match only the final token.
    So 'The Rob*' instead of 'The*' 'Rob*' for keyword matching."""
    tokens = _TOKEN_RE.findall(raw)
    if not tokens:
        return ""
    quoted = [f'"{t}"' for t in tokens[:-1]]
    quoted.append(f'"{tokens[-1]}"*')
    return " ".join(quoted)


def _parse_json(value: str | None) -> Any:
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _parse_mood_dict(raw: str | None) -> dict[str, float]:
    """Return normalized {mood: float} confidence scores, or {} when missing/invalid."""
    parsed = _parse_json(raw)
    if not isinstance(parsed, dict):
        return {}
    return {
        k.strip(): float(v)
        for k, v in parsed.items()
        if isinstance(k, str) and not isinstance(v, bool) and isinstance(v, (int, float))
    }


_MOOD_CANONICAL: dict[str, str] = {m.lower(): m for m in ALLOWED_MOODS}

def parse_mood_params(raw_moods: list[str] | None) -> list[str]:
    """Parse repeatable/comma-separated mood inputs, normalize, deduplicate, and validate."""
    if not raw_moods:
        return []
    seen: dict[str, None] = {}
    for entry in raw_moods:
        for token in entry.split(","):
            raw_key = token.strip().lower()
            if not raw_key:
                continue
            canonical = _MOOD_CANONICAL.get(raw_key)
            if canonical is None:
                raise ValueError(f"Invalid mood filter: {token.strip()!r}")
            seen[canonical] = None
    return list(seen)


def get_health(conn: sqlite3.Connection) -> dict[str, Any]:
    """Return catalog row count and snapshot version."""
    meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
    row_count = conn.execute("SELECT COUNT(*) FROM books").fetchone()[0]
    return {
        "status": "ok",
        "row_count": row_count,
        "snapshot_version": meta.get("snapshot_version", "unknown"),
    }


def get_moods(conn: sqlite3.Connection) -> dict[str, list[str]]:
    """Return sorted distinct mood keys present in book_moods."""
    rows = conn.execute(
        "SELECT DISTINCT mood FROM book_moods ORDER BY mood ASC"
    ).fetchall()
    return {"moods": [r[0] for r in rows]}


def _build_book_filters(
    *,
    q: str | None = None,
    moods: list[str] | None = None,
    filters: dict[str, Any] | None = None,
    valence_min: float | None = None,
    valence_max: float | None = None,
    arousal_min: float | None = None,
    arousal_max: float | None = None,
) -> tuple[str, str, list[Any], bool, str]:
    """Build shared FROM/WHERE SQL clauses and bound parameters for catalog queries."""
    unique_moods = parse_mood_params(moods)
    where_clauses: list[str] = []
    params: list[Any] = []
    join_fts = False
    raw_q = " ".join(q.split()) if q else ""

    if raw_q:
        fts_expr = _fts_query(raw_q)
        if fts_expr:
            join_fts = True
            where_clauses.append("books_fts MATCH ?")
            params.append(fts_expr)

    if unique_moods:
        placeholders = ", ".join("?" for _ in unique_moods)
        where_clauses.append(
            f"b.hpl_index IN ("
            f"SELECT hpl_index FROM book_moods "
            f"WHERE mood IN ({placeholders}) "
            f"GROUP BY hpl_index "
            f"HAVING COUNT(DISTINCT mood) = ?"
            f")"
        )
        params.extend(unique_moods)
        params.append(len(unique_moods))

    for field, value in (filters or {}).items():
        if value is None or value == "":
            continue
        col = ALLOWED_COLUMNS.get(field)
        if not col:
            raise ValueError(f"Invalid filter column: {field!r}")
        if field == "first_author":
            where_clauses.append(f"b.{col} LIKE ?")
            params.append(f"%{value}%")
        else:
            where_clauses.append(f"LOWER(b.{col}) = LOWER(?)")
            params.append(value)

    if valence_min is not None:
        where_clauses.append("b.valence >= ?")
        params.append(valence_min)
    if valence_max is not None:
        where_clauses.append("b.valence <= ?")
        params.append(valence_max)
    if arousal_min is not None:
        where_clauses.append("b.arousal >= ?")
        params.append(arousal_min)
    if arousal_max is not None:
        where_clauses.append("b.arousal <= ?")
        params.append(arousal_max)

    from_sql = (
        "books b JOIN books_fts ON books_fts.rowid = b.hpl_index"
        if join_fts
        else "books b"
    )
    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    return from_sql, where_sql, params, join_fts, raw_q


def group_books(
    conn: sqlite3.Connection,
    *,
    group_by: str,
    limit: int = 20,
    q: str | None = None,
    moods: list[str] | None = None,
    filters: dict[str, Any] | None = None,
    valence_min: float | None = None,
    valence_max: float | None = None,
    arousal_min: float | None = None,
    arousal_max: float | None = None,
) -> dict[str, Any]:
    """Return grouped counts applying the same filters as query_books."""
    col = ALLOWED_COLUMNS.get(group_by)
    if not col:
        raise ValueError(f"Invalid group_by column: {group_by!r}")

    from_sql, where_sql, params, _, _ = _build_book_filters(
        q=q,
        moods=moods,
        filters=filters,
        valence_min=valence_min,
        valence_max=valence_max,
        arousal_min=arousal_min,
        arousal_max=arousal_max,
    )
    capped_limit = max(1, min(int(limit), MAX_PAGE_SIZE))
    rows = conn.execute(
        f"SELECT b.{col} AS value, COUNT(*) AS count "
        f"FROM {from_sql} {where_sql} "
        f"GROUP BY b.{col} ORDER BY count DESC, value ASC LIMIT ?",
        [*params, capped_limit],
    ).fetchall()
    return {
        "group_by": group_by,
        "buckets": [{"value": r["value"], "count": r["count"]} for r in rows],
    }


def query_books(
    conn: sqlite3.Connection,
    *,
    page: int = 1,
    page_size: int = 25,
    sort_by: str | None = None,
    sort_dir: str = "asc",
    q: str | None = None,
    moods: list[str] | None = None,
    filters: dict[str, Any] | None = None,
    valence_min: float | None = None,
    valence_max: float | None = None,
    arousal_min: float | None = None,
    arousal_max: float | None = None,
) -> dict[str, Any]:
    """Return paginated summary rows plus total matching count."""
    if sort_by is not None and sort_by not in VALID_SORT_BY:
        raise ValueError(f"Invalid sort_by column: {sort_by!r}")
    direction = sort_dir.lower()
    if direction not in ("asc", "desc"):
        raise ValueError(f"Invalid sort_dir: {sort_dir!r}")

    page = max(1, page)
    page_size = max(1, min(page_size, MAX_PAGE_SIZE))
    offset = (page - 1) * page_size

    from_sql, where_sql, params, join_fts, raw_q = _build_book_filters(
        q=q,
        moods=moods,
        filters=filters,
        valence_min=valence_min,
        valence_max=valence_max,
        arousal_min=arousal_min,
        arousal_max=arousal_max,
    )

    total = conn.execute(
        f"SELECT COUNT(*) FROM {from_sql} {where_sql}", params
    ).fetchone()[0]

    if sort_by is None or sort_by == RELEVANCE_SORT:
        effective_sort_by = RELEVANCE_SORT if join_fts else "hpl_index"
    else:
        effective_sort_by = sort_by

    order_params: list[Any] = []
    if effective_sort_by == RELEVANCE_SORT:
        order_by_sql = (
            "CASE "
            "WHEN LOWER(b.title) = LOWER(?) THEN 0 "
            "WHEN INSTR(LOWER(b.title), LOWER(?)) > 0 THEN 1 "
            "ELSE 2 "
            "END ASC, "
            "bm25(books_fts, 10.0, 3.0, 1.0) ASC, "
            "b.hpl_index ASC"
        )
        order_params.extend([raw_q, raw_q])
    elif effective_sort_by == "first_list_appearance":
        is_valid = (
            "b.first_list_appearance GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'"
        )
        order_by_sql = (
            f"CASE WHEN {is_valid} THEN 0 ELSE 1 END ASC, "
            f"CASE WHEN {is_valid} THEN b.first_list_appearance END {direction.upper()}, "
            f"b.hpl_index ASC"
        )
    else:
        sort_col = ALLOWED_COLUMNS[effective_sort_by]
        order_by_sql = f"b.{sort_col} {direction.upper()}, b.hpl_index ASC"

    summary_cols = ", ".join(f"b.{c}" for c in SUMMARY_SQL_COLUMNS)
    rows = conn.execute(
        f"SELECT {summary_cols}, b.mood_weights_json FROM {from_sql} {where_sql} "
        f"ORDER BY {order_by_sql} "
        f"LIMIT ? OFFSET ?",
        [*params, *order_params, page_size, offset],
    ).fetchall()

    items: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        raw_moods = item.pop("mood_weights_json", None)
        item["mood_weights"] = _parse_mood_dict(raw_moods)
        items.append(item)

    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
    }

def get_book(conn: sqlite3.Connection, book_id: int) -> dict[str, Any] | None:
    """Return the complete structured row for a single book, or None."""
    row = conn.execute("SELECT * FROM books WHERE hpl_index = ?", (book_id,)).fetchone()
    if row is None:
        return None
    data = dict(row)
    raw_moods = data.get("mood_weights_json")
    for field in JSON_FIELDS:
        if field in data:
            data[field] = _parse_json(data[field])
    data["mood_weights"] = _parse_mood_dict(raw_moods)
    return data
