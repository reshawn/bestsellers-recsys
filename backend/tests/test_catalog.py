"""Offline tests for catalog DB ingestion and FastAPI endpoints."""

import csv
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from build_db import CSV_COLUMNS, build_db
from db import SUMMARY_COLUMNS


def test_build_db_creates_rows_indexes_and_fts(sample_csv: Path, tmp_path: Path):
    db_path = tmp_path / "built.db"
    count = build_db(sample_csv, db_path)
    assert count == 25
    assert db_path.exists()

    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM books").fetchone()[0] == 25
        assert conn.execute("SELECT COUNT(*) FROM books_fts").fetchone()[0] == 25
        assert conn.execute("SELECT COUNT(*) FROM book_moods").fetchone()[0] > 0
        # Row 0 has empty mood_weights_json, so it must have zero mood rows.
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM book_moods WHERE hpl_index = 0"
            ).fetchone()[0]
            == 0
        )
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        assert meta["row_count"] == "25"
        assert len(meta["snapshot_version"]) == 12
    finally:
        conn.close()


def test_health_endpoint(client: TestClient):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["row_count"] == 25
    assert isinstance(body["snapshot_version"], str)
    assert len(body["snapshot_version"]) == 12


def test_list_books_returns_summary_fields_only(client: TestClient):
    resp = client.get("/api/books?page=1&page_size=5")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 25
    assert body["page"] == 1
    assert body["page_size"] == 5
    assert len(body["items"]) == 5
    assert set(body["items"][0].keys()) == set(SUMMARY_COLUMNS)
    # Row 0 has empty mood_weights_json -> parsed as {}
    assert body["items"][0]["mood_weights"] == {}


def test_multi_field_filtering(client: TestClient):
    resp = client.get(
        "/api/books",
        params={"category": "fiction", "perceived_pace": "fast", "first_author": "Ada"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] >= 1
    for item in body["items"]:
        assert item["category"] == "fiction"
        assert item["perceived_pace"] == "fast"
        assert "Ada" in item["first_author"]

    range_resp = client.get(
        "/api/books", params={"valence_min": 0.4, "valence_max": 0.8}
    )
    assert range_resp.status_code == 200
    assert range_resp.json()["total"] >= 1
    assert all(0.4 <= r["valence"] <= 0.8 for r in range_resp.json()["items"])


def test_sorting_asc_and_desc(client: TestClient):
    asc = client.get("/api/books", params={"sort_by": "valence", "sort_dir": "asc"})
    desc = client.get("/api/books", params={"sort_by": "valence", "sort_dir": "desc"})
    assert asc.status_code == 200
    assert desc.status_code == 200
    asc_vals = [r["valence"] for r in asc.json()["items"]]
    desc_vals = [r["valence"] for r in desc.json()["items"]]
    assert asc_vals == sorted(asc_vals)
    assert desc_vals == sorted(desc_vals, reverse=True)


def test_invalid_sort_allowlist_rejected(client: TestClient):
    bad_col = client.get("/api/books", params={"sort_by": "description; DROP TABLE books"})
    assert bad_col.status_code == 400

    bad_dir = client.get("/api/books", params={"sort_dir": "sideways"})
    assert bad_dir.status_code == 400


def test_fts5_keyword_search(client: TestClient):
    # Matches description text
    resp = client.get("/api/books", params={"q": "quantum astronomer"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    assert body["items"][0]["hpl_index"] == 5
    assert body["items"][0]["title"] == "Signal Beyond Orion"

    # Matches author text
    by_author = client.get("/api/books", params={"q": "Lovelace"})
    assert by_author.status_code == 200
    assert by_author.json()["total"] == 3

    # Punctuation does not cause FTS5 syntax error
    punct = client.get("/api/books", params={"q": 'quantum-signal: "deep?"'})
    assert punct.status_code == 200


def test_pagination_boundaries(client: TestClient):
    page2 = client.get("/api/books", params={"page": 2, "page_size": 10})
    assert page2.status_code == 200
    body = page2.json()
    assert body["total"] == 25
    assert [r["hpl_index"] for r in body["items"]] == list(range(10, 20))

    empty_page = client.get("/api/books", params={"page": 5, "page_size": 10})
    assert empty_page.status_code == 200
    assert empty_page.json()["total"] == 25
    assert empty_page.json()["items"] == []

    # page_size capped at 100
    too_large = client.get("/api/books", params={"page_size": 101})
    assert too_large.status_code == 422

    # page must be >= 1
    bad_page = client.get("/api/books", params={"page": 0})
    assert bad_page.status_code == 422


def test_book_detail_full_fields_and_404(client: TestClient):
    resp = client.get("/api/books/5")
    assert resp.status_code == 200
    book = resp.json()
    assert book["hpl_index"] == 5
    assert book["title"] == "Signal Beyond Orion"
    assert book["description"].startswith("An astronomer uncovers")
    assert isinstance(book["subject_list"], list)
    assert isinstance(book["mood_weights_json"], dict)
    assert book["mood_weights"] == {
        "immersive": 0.9,
        "mysterious": 0.7,
        "clever": 0.4,
    }
    assert "writing_style" in book
    assert "author_experience" in book

    missing = client.get("/api/books/999999")
    assert missing.status_code == 404


def test_book_moods_rebuild_and_malformed_json(tmp_path: Path):
    csv_path = tmp_path / "moods_edge.csv"
    bad_values = ["", "{}", "{not-json", '["a", "list"]', '{"Dark": 0.8, "bad": "x"}']
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for idx, raw_mood in enumerate(bad_values):
            row = {c: "" for c in CSV_COLUMNS}
            row["hpl_index"] = idx
            row["title"] = f"Edge {idx}"
            row["first_author"] = "Tester"
            row["mood_weights_json"] = raw_mood
            writer.writerow(row)

    db_path = tmp_path / "edge.db"
    build_db(csv_path, db_path)
    # Rebuild in place to verify idempotency.
    build_db(csv_path, db_path)

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT hpl_index, mood, weight FROM book_moods ORDER BY hpl_index, mood"
        ).fetchall()
        assert rows == [(4, "dark", 0.8)]
    finally:
        conn.close()


def test_mood_filtering_and_semantics(client: TestClient):
    # Single mood key existence
    single = client.get("/api/books", params={"mood": "mysterious"})
    assert single.status_code == 200
    assert single.json()["total"] == 2
    assert {r["hpl_index"] for r in single.json()["items"]} == {5, 8}

    # Multi-mood AND via comma-separated format excludes partial matches (rows 2 & 8)
    comma = client.get("/api/books", params={"mood": "immersive,mysterious"})
    assert comma.status_code == 200
    assert comma.json()["total"] == 1
    assert [r["hpl_index"] for r in comma.json()["items"]] == [5]
    assert comma.json()["items"][0]["mood_weights"] == {
        "immersive": 0.9,
        "mysterious": 0.7,
        "clever": 0.4,
    }

    # Repeatable query params, whitespace, uppercase, empty tokens, duplicates
    repeat = client.get(
        "/api/books",
        params={"mood": [" Immersive , ", "MYSTERIOUS", "immersive", ""]},
    )
    assert repeat.status_code == 200
    assert repeat.json()["total"] == 1
    assert [r["hpl_index"] for r in repeat.json()["items"]] == [5]

    # Duplicate single mood deduplicates properly
    dedup = client.get("/api/books", params={"mood": "mysterious,mysterious"})
    assert dedup.status_code == 200
    assert dedup.json()["total"] == 2


def test_mood_filtering_composition_and_allowlist(client: TestClient):
    # Composes with existing filters and FTS5 search
    composed = client.get(
        "/api/books",
        params={
            "mood": "immersive",
            "category": "fiction",
            "first_author": "Ada",
            "q": "quantum",
        },
    )
    assert composed.status_code == 200
    assert composed.json()["total"] == 1
    assert composed.json()["items"][0]["hpl_index"] == 5

    # Valid allowlisted mood absent from the synthetic DB returns 200 with 0 results
    absent_valid = client.get("/api/books", params={"mood": "whimsical"})
    assert absent_valid.status_code == 200
    assert absent_valid.json()["total"] == 0
    assert absent_valid.json()["items"] == []

    # Unknown mood rejected with HTTP 400
    unknown = client.get("/api/books", params={"mood": "nostalgic"})
    assert unknown.status_code == 400

    mixed_unknown = client.get("/api/books", params={"mood": "dark,not-a-mood"})
    assert mixed_unknown.status_code == 400


def test_moods_endpoint(client: TestClient):
    resp = client.get("/api/moods")
    assert resp.status_code == 200
    moods = resp.json()["moods"]
    assert moods == sorted(moods)
    assert "whimsical" not in moods
    assert {"adventurous", "clever", "dark", "funny", "hopeful", "immersive", "mysterious", "reflective", "tense"} == set(moods)


def test_moods_endpoint_empty_db(tmp_path: Path, monkeypatch):
    csv_path = tmp_path / "empty_moods.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
    db_path = tmp_path / "empty.db"
    build_db(csv_path, db_path)
    monkeypatch.setenv("CATALOG_DB_PATH", str(db_path))

    from main import app

    empty_client = TestClient(app)
    resp = empty_client.get("/api/moods")
    assert resp.status_code == 200
    assert resp.json() == {"moods": []}
