"""Standalone CPU-only SASRec (``metadata_only``) recommender using ONNX Runtime.

Why ONNX Runtime instead of PyTorch at serving time:
  - ``onnxruntime`` (CPUExecutionProvider) is ~10x smaller than CPU PyTorch
    for Cloud Run deployments, starts in milliseconds, and preserves exact
    numerical parity with the exported ``SideInfoSASRec(mode="metadata_only")``
    checkpoint from ``notebooks/qwen3_embed_4b_recsys_eval_amazon_reviews_dataset.ipynb``.
  - No runtime text encoding is performed: item feature vectors are already
    folded into the exported model's ``item_feats`` buffer and ``feat_proj`` layer.

Expected ONNX model contract (``metadata_only``):
  - Input ``input_ids``: ``int64[batch, max_len]``
      * ``0`` = ``[PAD]``
      * ``1..n_subset`` = trained in-catalog book tokens
      * ``n_subset + 1`` = shared ``[OUT_OF_SUBSET]`` token (``oos_idx``)
  - Optional input ``sent_ids``: ``int64[batch, max_len]``
      * Only required when ``use_sentiment=True`` in the exported model.
      * Uses ``0`` for pad positions and ``1`` for present/positive history items.
  - Output ``logits``: ``float32[batch, n_subset]``
      * Scores aligned with catalog token indices ``1..n_subset`` (column ``j``
        corresponds to token ``j + 1``).

Expected ID-map JSON schema (``id_map_path``):
  {
    "max_len": 50,
    "oos_idx": 13512,
    "use_sentiment": false,
    "catalog_id_to_token": {"0": 1, "1": 2, ...},
    "oos_items": {
      "B000FAKE01": {"title": "Some Non-NYT Book", "author": "Jane Doe", "token_id": 13512}
    }
  }

Graceful fallback:
  - If ``model_path`` or ``id_map_path`` is missing on disk, initialization
    succeeds in degraded mode (``is_ready == False``) and
    ``recommend_from_history`` returns ``status="skipped"`` with
    ``reason="model_unavailable"`` rather than crashing or guessing.
  - Books present in SQLite (e.g., weekly CSV additions) that are absent from
    ``catalog_id_to_token`` are explicitly marked ``sasrec_eligible=False`` so
    they are never silently misrouted to ``oos_idx`` or another item's token.
"""

from __future__ import annotations

from contextlib import closing
from difflib import SequenceMatcher
from functools import lru_cache
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional only if package missing
    ort = None  # type: ignore[assignment]

try:
    from .db import SUMMARY_SQL_COLUMNS, _parse_mood_dict, connect_ro, get_db_path
except ImportError:
    from db import SUMMARY_SQL_COLUMNS, _parse_mood_dict, connect_ro, get_db_path

logger = logging.getLogger(__name__)

_NORM_RE = re.compile(r"[^a-z0-9]+")
_DEFAULT_MAX_LEN = 50
_DEFAULT_FUZZY_THRESHOLD = 0.72
_DEFAULT_MODEL_PATH = Path("artifacts/sasrec_metadata_only.onnx")
_DEFAULT_ID_MAP_PATH = Path("artifacts/sasrec_id_map.json")


def _normalize_title(title: str) -> str:
    return _NORM_RE.sub(" ", str(title).lower()).strip()


def _fetch_books_by_ids(
    conn, book_ids: list[int]
) -> dict[int, dict[str, Any]]:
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


class SASRecRecommender:
    """CPU-only ``metadata_only`` SASRec recommender backed by ONNX Runtime."""

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        model_path: Path | str | None = None,
        id_map_path: Path | str | None = None,
        fuzzy_threshold: float = _DEFAULT_FUZZY_THRESHOLD,
    ) -> None:
        self.db_path = Path(db_path or get_db_path())
        self.fuzzy_threshold = fuzzy_threshold

        self.max_len: int = _DEFAULT_MAX_LEN
        self.oos_idx: int | None = None
        self.use_sentiment: bool = False
        self.n_subset: int = 0

        # Explicit eligibility/token maps: never infer token IDs from row order.
        self._catalog_id_to_token: dict[str, int] = {}
        self._token_to_catalog_id: dict[int, int] = {}
        self._oos_items: dict[str, dict[str, Any]] = {}
        self._session: Any = None
        self._input_names: set[str] = set()

        resolved_id_map = (
            id_map_path
            or os.environ.get("SASREC_ID_MAP_PATH", "").strip()
            or _DEFAULT_ID_MAP_PATH
        )
        resolved_model = (
            model_path
            or os.environ.get("SASREC_MODEL_PATH", "").strip()
            or _DEFAULT_MODEL_PATH
        )
        self._load_id_map(Path(resolved_id_map))
        self._load_model(Path(resolved_model))

    @property
    def is_ready(self) -> bool:
        return self._session is not None and bool(self._catalog_id_to_token)

    def _load_id_map(self, path: Path) -> None:
        if not path.exists():
            logger.warning("SASRec ID map missing at %s; recommender degraded.", path)
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        self.max_len = int(data.get("max_len", _DEFAULT_MAX_LEN))
        self.use_sentiment = bool(data.get("use_sentiment", False))

        raw_cat = data.get("catalog_id_to_token", {})
        self._catalog_id_to_token = {str(k).strip(): int(v) for k, v in raw_cat.items()}
        self._token_to_catalog_id = {
            tok: int(bid) for bid, tok in self._catalog_id_to_token.items()
        }
        self.n_subset = len(self._catalog_id_to_token)

        default_oos = self.n_subset + 1 if self.n_subset else None
        self.oos_idx = int(data["oos_idx"]) if "oos_idx" in data else default_oos

        raw_oos = data.get("oos_items", {})
        self._oos_items = {}
        for item_id, meta in raw_oos.items():
            key = str(item_id).strip()
            entry = dict(meta) if isinstance(meta, dict) else {"title": str(meta)}
            tok = entry.get("token_id", self.oos_idx)
            entry["token_id"] = int(tok) if tok is not None else None
            entry["title"] = str(entry.get("title", ""))
            entry["author"] = str(entry.get("author", ""))
            self._oos_items[key] = entry

    def _load_model(self, path: Path) -> None:
        if not path.exists():
            logger.warning("SASRec ONNX checkpoint missing at %s; recommender degraded.", path)
            return
        if ort is None:
            logger.warning("onnxruntime is not installed; recommender degraded.")
            return
        self._session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        self._input_names = {inp.name for inp in self._session.get_inputs()}

    def get_id_metadata(self, item_id: int | str) -> dict[str, Any]:
        """Return explicit source and SASRec eligibility metadata for an ID."""
        key = str(item_id).strip()
        if key in self._catalog_id_to_token:
            return {
                "id": int(key) if key.isdigit() else key,
                "source": "catalog",
                "sasrec_eligible": True,
                "token_id": self._catalog_id_to_token[key],
            }
        if key in self._oos_items:
            tok = self._oos_items[key].get("token_id")
            return {
                "id": key,
                "source": "out_of_catalog_training",
                "sasrec_eligible": tok is not None,
                "token_id": tok,
            }
        return {
            "id": key,
            "source": "unseen",
            "sasrec_eligible": False,
            "token_id": None,
        }

    def _load_lookup_entries(self) -> list[dict[str, Any]]:
        """Collect normalized title lookup entries from SQLite and OOS training map."""
        entries: list[dict[str, Any]] = []
        if self.db_path.exists():
            with closing(connect_ro(self.db_path)) as conn:
                rows = conn.execute(
                    "SELECT hpl_index, title, first_author FROM books ORDER BY hpl_index ASC"
                ).fetchall()
            for row in rows:
                bid = int(row[0])
                title = str(row[1])
                key = str(bid)
                in_map = key in self._catalog_id_to_token
                entries.append(
                    {
                        "id": bid,
                        "title": title,
                        "norm_title": _normalize_title(title),
                        "author": str(row[2] or ""),
                        "source": "catalog" if in_map else "catalog_unseen",
                        "sasrec_eligible": in_map,
                        "token_id": self._catalog_id_to_token.get(key),
                    }
                )

        for item_id, meta in sorted(self._oos_items.items()):
            title = meta["title"]
            if not title:
                continue
            tok = meta.get("token_id")
            entries.append(
                {
                    "id": item_id,
                    "title": title,
                    "norm_title": _normalize_title(title),
                    "author": meta.get("author", ""),
                    "source": "out_of_catalog_training",
                    "sasrec_eligible": tok is not None,
                    "token_id": tok,
                }
            )
        return entries

    def resolve_titles(self, user_titles: Sequence[str]) -> dict[str, Any]:
        """Resolve user-supplied book titles against SQLite and OOS training items.

        Returns matched records, ``matched_ids``, ``sasrec_eligible_ids``, and
        any ``unmatched_titles`` without silently promoting unseen books.
        """
        if not user_titles:
            return {
                "matches": [],
                "matched_ids": [],
                "sasrec_eligible_ids": [],
                "unmatched_titles": [],
            }

        entries = self._load_lookup_entries()
        exact_index: dict[str, list[dict[str, Any]]] = {}
        for entry in entries:
            exact_index.setdefault(entry["norm_title"], []).append(entry)

        matches: list[dict[str, Any]] = []
        matched_ids: list[int | str] = []
        sasrec_eligible_ids: list[int | str] = []
        unmatched_titles: list[str] = []

        for raw in user_titles:
            raw_str = str(raw).strip()
            norm = _normalize_title(raw_str)
            if not norm:
                unmatched_titles.append(raw_str)
                continue

            best: dict[str, Any] | None = None
            match_type = ""
            best_score = 0.0

            if norm in exact_index:
                # Prefer catalog entries over OOS entries on exact title ties.
                candidates = exact_index[norm]
                best = next((c for c in candidates if c["sasrec_eligible"] and c["source"] == "catalog"), None)
                if best is None:
                    best = next((c for c in candidates if c["source"] == "catalog_unseen"), candidates[0])
                match_type = "exact"
                best_score = 1.0
            else:
                for entry in entries:
                    cand_norm = entry["norm_title"]
                    if not cand_norm:
                        continue
                    ratio = SequenceMatcher(None, norm, cand_norm).ratio()
                    if ratio > best_score:
                        best_score = ratio
                        best = entry
                if best is not None and best_score >= self.fuzzy_threshold:
                    match_type = "fuzzy"
                else:
                    best = None

            if best is None:
                unmatched_titles.append(raw_str)
                continue

            record = {
                "query": raw_str,
                "id": best["id"],
                "title": best["title"],
                "author": best["author"],
                "source": best["source"],
                "match_type": match_type,
                "score": round(best_score, 4),
                "sasrec_eligible": best["sasrec_eligible"],
                "token_id": best["token_id"],
            }
            matches.append(record)
            matched_ids.append(best["id"])
            if best["sasrec_eligible"]:
                sasrec_eligible_ids.append(best["id"])

        return {
            "matches": matches,
            "matched_ids": matched_ids,
            "sasrec_eligible_ids": sasrec_eligible_ids,
            "unmatched_titles": unmatched_titles,
        }

    def recommend_from_history(
        self, book_ids: Sequence[int | str], top_k: int = 10
    ) -> dict[str, Any]:
        """Run CPU SASRec inference on validated history IDs and return enriched rows.

        Returns ``status="skipped"`` (never guesses) if no eligible IDs are
        supplied or the ONNX model artifact is unavailable.
        """
        if top_k <= 0:
            return {
                "status": "skipped",
                "reason": "invalid_top_k",
                "items": [],
                "used_ids": [],
                "skipped_ids": list(book_ids),
            }

        used_ids: list[int | str] = []
        skipped_ids: list[int | str] = []
        seq_tokens: list[int] = []
        seen_catalog_tokens: set[int] = set()

        for raw_id in book_ids:
            meta = self.get_id_metadata(raw_id)
            tok = meta["token_id"]
            if not meta["sasrec_eligible"] or tok is None:
                skipped_ids.append(raw_id)
                continue
            used_ids.append(meta["id"])
            seq_tokens.append(int(tok))
            if meta["source"] == "catalog":
                seen_catalog_tokens.add(int(tok))

        if not seq_tokens:
            return {
                "status": "skipped",
                "reason": "no_eligible_ids",
                "items": [],
                "used_ids": [],
                "skipped_ids": skipped_ids,
            }

        if not self.is_ready:
            return {
                "status": "skipped",
                "reason": "model_unavailable",
                "items": [],
                "used_ids": used_ids,
                "skipped_ids": skipped_ids,
            }

        # Left-pad with 0 or right-truncate to max_len (matches EvalSeqDataset).
        trimmed = seq_tokens[-self.max_len :]
        pad = self.max_len - len(trimmed)
        input_ids = np.concatenate(
            [np.zeros(pad, dtype=np.int64), np.asarray(trimmed, dtype=np.int64)]
        )[None, :]

        feeds: dict[str, np.ndarray] = {"input_ids": input_ids}
        if "sent_ids" in self._input_names or self.use_sentiment:
            sent_vals = np.ones(len(trimmed), dtype=np.int64)
            sent_ids = np.concatenate([np.zeros(pad, dtype=np.int64), sent_vals])[None, :]
            feeds["sent_ids"] = sent_ids

        logits = np.asarray(self._session.run(None, feeds)[0][0], dtype=np.float32).copy()

        # Mask already-seen catalog input items so they are never recommended back.
        for tok in seen_catalog_tokens:
            col = tok - 1
            if 0 <= col < logits.shape[0]:
                logits[col] = -np.inf

        # Deterministic tie-breaking: descending score, then ascending token index.
        cols = np.arange(logits.shape[0], dtype=np.int64)
        valid_mask = np.isfinite(logits)
        valid_cols = cols[valid_mask]
        valid_scores = logits[valid_mask]
        order = np.lexsort((valid_cols, -valid_scores))[:top_k]

        ranked_pairs: list[tuple[int, float]] = []
        for idx in order:
            col = int(valid_cols[idx])
            tok = col + 1
            bid = self._token_to_catalog_id.get(tok)
            if bid is not None:
                ranked_pairs.append((bid, float(valid_scores[idx])))

        with closing(connect_ro(self.db_path)) as conn:
            books = _fetch_books_by_ids(conn, [bid for bid, _ in ranked_pairs])

        items: list[dict[str, Any]] = []
        for rank, (bid, score) in enumerate(ranked_pairs, start=1):
            book = books.get(bid)
            if book is None:
                continue
            book["rank"] = rank
            book["score"] = score
            items.append(book)

        return {
            "status": "ok",
            "reason": None,
            "items": items,
            "used_ids": used_ids,
            "skipped_ids": skipped_ids,
        }


@lru_cache(maxsize=1)
def get_recommender() -> SASRecRecommender:
    """Return a process-level SASRecRecommender singleton."""
    return SASRecRecommender()