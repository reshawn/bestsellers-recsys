"""Shared pytest fixtures for catalog build and API tests."""

import csv
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Allow importing backend modules whether pytest runs from repo root or backend/.
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from build_db import CSV_COLUMNS, build_db
from main import app

_CATEGORIES = ("fiction", "non-fiction")
_FICTION_SUBCATS = ("Mystery", "Sci-Fi", "Fantasy", "Thriller", "Romance")
_NONFIC_SUBCATS = ("history_and_biography", "science_mathematics_and_technology")
_PACES = ("slow", "medium", "fast")


def _make_row(i: int) -> dict[str, object]:
    is_fiction = i % 3 != 0
    category = _CATEGORIES[0] if is_fiction else _CATEGORIES[1]
    cat8 = (
        _FICTION_SUBCATS[i % len(_FICTION_SUBCATS)]
        if is_fiction
        else _NONFIC_SUBCATS[i % len(_NONFIC_SUBCATS)]
    )
    cat100 = f"FIC0{i % 9}0000" if is_fiction else f"NON0{i % 9}0000"
    pace_idx = i % 3
    pace = _PACES[pace_idx]
    plot_pace_idx = (i + 1) % 3
    plot_pace = _PACES[plot_pace_idx]
    valence = round(-0.8 + (i / 24) * 1.6, 2)
    arousal = round(-0.5 + ((24 - i) / 24) * 1.3, 2)

    special_desc = (
        "An astronomer uncovers a quantum signal echoing from deep space."
        if i == 5
        else f"Synthetic description for catalog entry number {i}."
    )
    title = "Signal Beyond Orion" if i == 5 else f"Synthetic Book {i:02d}"
    author = "Ada Lovelace" if i in (2, 5, 8) else f"Author {i % 7}"

    if i == 0:
        mood_weights_raw = ""
    elif i == 2:
        mood_weights_raw = json.dumps({"immersive": 0.6, "dark": 0.5})
    elif i == 5:
        mood_weights_raw = json.dumps(
            {"immersive": 0.9, "mysterious": 0.7, "clever": 0.4}
        )
    elif i == 8:
        mood_weights_raw = json.dumps({"mysterious": 0.8, "tense": 0.6})
    elif i % 4 == 0:
        mood_weights_raw = json.dumps({"dark": 0.7, "tense": 0.5})
    elif i % 4 == 1:
        mood_weights_raw = json.dumps({"hopeful": 0.6, "reflective": 0.4})
    elif i % 4 == 2:
        mood_weights_raw = json.dumps({"adventurous": 0.8, "immersive": 0.5})
    else:
        mood_weights_raw = json.dumps({"funny": 0.75, "clever": 0.35})

    return {
        "hpl_index": i,
        "title": title,
        "first_author": author,
        "category": category,
        "description": special_desc,
        "subject_list": json.dumps([cat8.lower(), "bestseller"]),
        "genre_names_list": json.dumps([cat8.lower()]),
        "place_list": json.dumps(["new york"] if i % 2 == 0 else []),
        "time_list": json.dumps(["2020s"] if i % 4 == 0 else []),
        "person_list": json.dumps([]),
        "first_sentence_text": f"It began on day {i}." if i % 2 == 0 else "",
        "cat8_single": cat8,
        "cat8_multi_json": json.dumps([cat8]),
        "cat100_single": cat100,
        "cat100_multi_json": json.dumps([cat100]),
        "mood_weights_json": mood_weights_raw,
        "perceived_pace": pace,
        "plot_pace": plot_pace,
        "perceived_pace_ord": pace_idx,
        "plot_pace_ord": plot_pace_idx,
        "valence": valence,
        "arousal": arousal,
        "writing_style": f"Crisp prose style sample {i}.",
        "author_experience": f"Published author bio sample {i}.",
    }


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    """Write a 25-row synthetic catalog CSV matching the real schema."""
    csv_path = tmp_path / "sample_catalog.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for i in range(25):
            writer.writerow(_make_row(i))
    return csv_path


@pytest.fixture
def catalog_db(sample_csv: Path, tmp_path: Path) -> Path:
    """Build a temporary SQLite catalog DB from the 25-row sample CSV."""
    db_path = tmp_path / "catalog.db"
    build_db(sample_csv, db_path)
    return db_path


@pytest.fixture
def client(catalog_db: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """FastAPI TestClient pointed at the temporary SQLite database."""
    monkeypatch.setenv("CATALOG_DB_PATH", str(catalog_db))
    return TestClient(app)
