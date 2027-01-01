"""Build a read-only SQLite catalog database (with FTS5) from the master CSV."""

import csv
import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path
import ast

DEFAULT_CSV_PATH = (
    Path(__file__).resolve().parent.parent
    / "llm-tasks/data/hydrogen_evaluation_and_generation/df_hydrogen_prepared_for_live.csv"
)
DEFAULT_DB_PATH = Path(__file__).resolve().parent / "catalog.db"

# Maps every allowed query/sort field to its SQLite column name.
ALLOWED_COLUMNS: dict[str, str] = {
    "hpl_index": "hpl_index",
    "title": "title",
    "first_author": "first_author",
    "category": "category",
    "cat8_single": "cat8_single",
    "cat100_single": "cat100_single",
    "perceived_pace": "perceived_pace",
    "plot_pace": "plot_pace",
    "perceived_pace_ord": "perceived_pace_ord",
    "plot_pace_ord": "plot_pace_ord",
    "valence": "valence",
    "arousal": "arousal",
    "first_list_appearance": "first_list_appearance"
}

SORTABLE_COLUMNS: frozenset[str] = frozenset(ALLOWED_COLUMNS)

# Explicit 22-mood allowlist derived from df_hydrogen_prepared.csv mood_weights_json keys.
ALLOWED_MOODS: frozenset[str] = frozenset(
    {
        "Adventurous",
        "Analytical",
        "Challenging",
        "Clever",
        "Dark",
        "Feel-Good",
        "Funny",
        "Hopeful",
        "Immersive",
        "Informative",
        "Inspiring",
        "Lighthearted",
        "Melancholic",
        "Mysterious",
        "Passionate",
        "Practical",
        "Reflective",
        "Relaxing",
        "Tense",
        "Thought-Provoking",
        "Unsettling",
        "Whimsical",
    }
)

CSV_COLUMNS = (
    "hpl_index",
    "title",
    "first_author",
    "category",
    "description",
    "subject_list",
    "genre_names_list",
    "place_list",
    "time_list",
    "person_list",
    "first_sentence_text",
    "cat8_single",
    "cat8_multi_json",
    "cat100_single",
    "cat100_multi_json",
    "mood_weights_json",
    "perceived_pace",
    "plot_pace",
    "perceived_pace_ord",
    "plot_pace_ord",
    "valence",
    "arousal",
    "writing_style",
    "author_experience",
    "first_list_appearance",
)

INT_COLUMNS = {"hpl_index", "perceived_pace_ord", "plot_pace_ord"}
FLOAT_COLUMNS = {"valence", "arousal"}

SCHEMA_SQL = """
CREATE TABLE books (
    hpl_index INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    first_author TEXT NOT NULL,
    category TEXT,
    description TEXT,
    subject_list TEXT,
    genre_names_list TEXT,
    place_list TEXT,
    time_list TEXT,
    person_list TEXT,
    first_sentence_text TEXT,
    cat8_single TEXT,
    cat8_multi_json TEXT,
    cat100_single TEXT,
    cat100_multi_json TEXT,
    mood_weights_json TEXT,
    perceived_pace TEXT,
    plot_pace TEXT,
    perceived_pace_ord INTEGER,
    plot_pace_ord INTEGER,
    valence REAL,
    arousal REAL,
    writing_style TEXT,
    author_experience TEXT,
    first_list_appearance TEXT
);

CREATE TABLE meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

DROP TABLE IF EXISTS book_moods;
CREATE TABLE book_moods (
    hpl_index INTEGER NOT NULL,
    mood TEXT NOT NULL,
    weight REAL NOT NULL,
    PRIMARY KEY (hpl_index, mood)
);

CREATE INDEX idx_book_moods_mood ON book_moods(mood, hpl_index);
CREATE INDEX idx_books_title ON books(title);
CREATE INDEX idx_books_author ON books(first_author);
CREATE INDEX idx_books_category ON books(category);
CREATE INDEX idx_books_cat8 ON books(cat8_single);
CREATE INDEX idx_books_cat100 ON books(cat100_single);
CREATE INDEX idx_books_perceived_pace ON books(perceived_pace);
CREATE INDEX idx_books_plot_pace ON books(plot_pace);
CREATE INDEX idx_books_valence ON books(valence);
CREATE INDEX idx_books_arousal ON books(arousal);
CREATE INDEX idx_books_first_list_appearance ON books(first_list_appearance);

CREATE VIRTUAL TABLE books_fts USING fts5(
    title,
    first_author,
    description,
    content='books',
    content_rowid='hpl_index'
);
"""


def _coerce(col: str, val: str):
    if val is None or val == "":
        return None
    if col in INT_COLUMNS:
        return int(float(val))
    if col in FLOAT_COLUMNS:
        return float(val)
    return val


def _snapshot_version(csv_path: Path) -> str:
    """Short SHA-256 prefix of the source CSV for cache/version reporting."""
    digest = hashlib.sha256()
    with csv_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def _parse_mood_rows(hpl_index: int, raw: str | None) -> list[tuple[int, str, float]]:
    """Extract normalized (hpl_index, mood, weight) rows from mood_weights_json."""
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return []
    if not isinstance(parsed, dict):
        return []
    rows: list[tuple[int, str, float]] = []
    for key, val in parsed.items():
        if not isinstance(key, str) or isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        mood = key.strip()
        if mood:
            rows.append((hpl_index, mood, float(val)))
    return rows


def build_db(csv_path: Path, db_path: Path) -> int:
    """Compile csv_path into a fresh SQLite database at db_path."""
    csv.field_size_limit(sys.maxsize)
    csv_path = Path(csv_path)
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Build into a sibling temp file then atomically replace.
    tmp_path = db_path.with_suffix(db_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    placeholders = ", ".join("?" for _ in CSV_COLUMNS)
    col_list = ", ".join(CSV_COLUMNS)
    insert_sql = f"INSERT INTO books ({col_list}) VALUES ({placeholders})"
    insert_mood_sql = (
        "INSERT OR REPLACE INTO book_moods (hpl_index, mood, weight) VALUES (?, ?, ?)"
    )

    conn = sqlite3.connect(tmp_path)
    try:
        conn.executescript(SCHEMA_SQL)
        row_count = 0
        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missing = [c for c in CSV_COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"CSV missing required columns: {missing}")

            batch = []
            mood_batch: list[tuple[int, str, float]] = []
            mood_col_idx = CSV_COLUMNS.index("mood_weights_json")
            for row in reader:
                coerced = [_coerce(c, row.get(c, "")) for c in CSV_COLUMNS]
                mood_rows = _parse_mood_rows(coerced[0], row.get("mood_weights_json"))
                coerced[mood_col_idx] = (
                    json.dumps({m: w for _, m, w in mood_rows}) if mood_rows else None
                )
                batch.append(tuple(coerced))
                mood_batch.extend(mood_rows)
                if len(batch) >= 1000:
                    conn.executemany(insert_sql, batch)
                    if mood_batch:
                        conn.executemany(insert_mood_sql, mood_batch)
                        mood_batch.clear()
                    row_count += len(batch)
                    batch.clear()
            if batch:
                conn.executemany(insert_sql, batch)
                if mood_batch:
                    conn.executemany(insert_mood_sql, mood_batch)
                row_count += len(batch)

        conn.execute("INSERT INTO books_fts(books_fts) VALUES('rebuild')")
        version = _snapshot_version(csv_path)
        conn.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            [
                ("snapshot_version", version),
                ("row_count", str(row_count)),
                ("source_file", csv_path.name),
            ],
        )
        conn.commit()
        conn.execute("VACUUM")
    finally:
        conn.close()

    os.replace(tmp_path, db_path)
    return row_count


def main() -> None:
    csv_path = Path(os.environ.get("CATALOG_CSV_PATH", DEFAULT_CSV_PATH))
    db_path = Path(os.environ.get("CATALOG_DB_PATH", DEFAULT_DB_PATH))
    count = build_db(csv_path, db_path)
    print(f"Built {db_path} with {count} rows from {csv_path}")


if __name__ == "__main__":
    main()
