"""Offline unit tests for standalone RAG retriever and ONNX SASRec recommender."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest

from rag import CatalogRetriever
from recommender import SASRecRecommender

N_BOOKS = 25
EMBED_DIM = 4


def _build_dummy_embeddings(tmp_path: Path, dtype=np.float16) -> tuple[Path, Path]:
    """Create a small deterministic normalized embedding matrix aligned with IDs 0..24."""
    vecs = np.zeros((N_BOOKS, EMBED_DIM), dtype=np.float32)
    # Give every book a baseline direction along axis 3 so ties are easy to test.
    vecs[:, 3] = 0.2
    # Strong semantic alignment along axis 0 for books 5, 10, 15.
    vecs[5] = [1.0, 0.0, 0.0, 0.0]
    vecs[10] = [0.9, 0.4359, 0.0, 0.0]
    vecs[15] = [0.8, 0.6, 0.0, 0.0]
    # Exact tie pair along axis 1 for books 2 and 7.
    vecs[2] = [0.0, 1.0, 0.0, 0.0]
    vecs[7] = [0.0, 1.0, 0.0, 0.0]
    # Book 0 has an all-zero vector (missing prose) and must score 0.0 safely.
    vecs[0] = [0.0, 0.0, 0.0, 0.0]

    emb_path = tmp_path / "embeddings.npy"
    ids_path = tmp_path / "book_ids.npy"
    np.save(emb_path, vecs.astype(dtype))
    np.save(ids_path, np.arange(N_BOOKS, dtype=np.int64))
    return emb_path, ids_path


def _build_dummy_sasrec_onnx(
    tmp_path: Path,
    *,
    n_subset: int = 20,
    max_len: int = 6,
    use_sentiment: bool = False,
) -> tuple[Path, Path]:
    """Build a tiny deterministic ONNX graph mimicking metadata_only SASRec logits.

    Output logits are computed deterministically as a linear projection of the
    embedding of the last non-pad token ID, so tests run offline with zero real
    model weights and verify input padding, OOS tokens, and masking.
    """
    n_vocab = n_subset + 2  # 0=PAD, 1..n_subset=catalog, n_subset+1=OOS
    oos_idx = n_subset + 1

    rng = np.random.default_rng(42)
    emb_table = rng.normal(0, 0.5, size=(n_vocab, 8)).astype(np.float32)
    emb_table[0] = 0.0
    proj = rng.normal(0, 0.5, size=(8, n_subset)).astype(np.float32)

    # Gather last token embedding: last_id = input_ids[:, -1]
    start_const = numpy_helper.from_array(np.array([-1], dtype=np.int64), name="start")
    end_const = numpy_helper.from_array(np.array([0], dtype=np.int64), name="end")
    # Slice [:, -1:] -> Gather along axis 1 with index max_len - 1
    idx_const = numpy_helper.from_array(np.array(max_len - 1, dtype=np.int64), name="last_idx")
    emb_init = numpy_helper.from_array(emb_table, name="emb_table")
    proj_init = numpy_helper.from_array(proj, name="proj")

    nodes = [
        helper.make_node("Gather", ["input_ids", "last_idx"], ["last_id"], axis=1),
        helper.make_node("Gather", ["emb_table", "last_id"], ["last_emb"], axis=0),
        helper.make_node("MatMul", ["last_emb", "proj"], ["logits"]),
    ]
    inputs = [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [None, max_len])]
    if use_sentiment:
        inputs.append(helper.make_tensor_value_info("sent_ids", TensorProto.INT64, [None, max_len]))

    graph = helper.make_graph(
        nodes=nodes,
        name="dummy_sasrec_metadata_only",
        inputs=inputs,
        outputs=[helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, n_subset])],
        initializer=[idx_const, emb_init, proj_init, start_const, end_const],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8

    model_path = tmp_path / "sasrec_metadata_only.onnx"
    onnx.save(model, str(model_path))

    # Leave catalog IDs 20..24 intentionally out of the trained mapping to simulate
    # newly added weekly-CSV books that are in SQLite but unseen by SASRec.
    id_map = {
        "max_len": max_len,
        "oos_idx": oos_idx,
        "use_sentiment": use_sentiment,
        "catalog_id_to_token": {str(i): i + 1 for i in range(n_subset)},
        "oos_items": {
            "AMZN_OOS_001": {
                "title": "The Forgotten Observatory",
                "author": "Carl Sagan",
                "token_id": oos_idx,
            },
            "AMZN_OOS_002": {
                "title": "Echoes of Kepler",
                "author": "Vera Rubin",
                "token_id": oos_idx,
            },
        },
    }
    id_map_path = tmp_path / "sasrec_id_map.json"
    id_map_path.write_text(json.dumps(id_map), encoding="utf-8")
    return model_path, id_map_path


# ---------------------------------------------------------------------------
# RAG tests
# ---------------------------------------------------------------------------


def test_rag_hybrid_cosine_bm25_rrf_ranking(catalog_db: Path, tmp_path: Path) -> None:
    emb_path, ids_path = _build_dummy_embeddings(tmp_path, dtype=np.float16)
    retriever = CatalogRetriever(
        catalog_db, embeddings_path=emb_path, book_ids_path=ids_path
    )
    assert retriever.has_embeddings is True
    assert retriever.embedding_dim == EMBED_DIM

    # Book 5 matches both the query text ("quantum signal orion") and axis 0.
    q_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    results = retriever.search_catalog(
        "quantum signal orion", query_embedding=q_vec, top_k=5
    )

    assert len(results) == 5
    assert results[0]["hpl_index"] == 5
    assert results[0]["retrieval_mode"] == "hybrid"
    assert results[0]["dense_score"] == pytest.approx(1.0, abs=1e-3)
    assert results[0]["bm25_score"] is not None and results[0]["bm25_score"] > 0.0

    # RRF score strictly exceeds a single-channel rank-1 score (1/61) for book 5.
    assert results[0]["rrf_score"] == pytest.approx(2.0 / (60 + 1))

    # Next dense matches should be 10 then 15.
    top_ids = [r["hpl_index"] for r in results]
    assert top_ids.index(10) < top_ids.index(15)


def test_rag_tie_stability_by_book_id(catalog_db: Path, tmp_path: Path) -> None:
    emb_path, ids_path = _build_dummy_embeddings(tmp_path, dtype=np.float32)
    retriever = CatalogRetriever(
        catalog_db, embeddings_path=emb_path, book_ids_path=ids_path
    )

    # Query along axis 1 gives identical cosine=1.0 for books 2 and 7, no BM25 hits.
    q_vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    results = retriever.search_catalog("zzzznonexistent", query_embedding=q_vec, top_k=4)

    assert [r["hpl_index"] for r in results[:2]] == [2, 7]
    assert results[0]["dense_score"] == pytest.approx(results[1]["dense_score"])
    assert results[0]["rrf_score"] == pytest.approx(1.0 / 61)
    assert results[1]["rrf_score"] == pytest.approx(1.0 / 62)
    assert results[0]["retrieval_mode"] == "dense"


def test_rag_graceful_bm25_fallback_without_query_embedding(
    catalog_db: Path, tmp_path: Path
) -> None:
    emb_path, ids_path = _build_dummy_embeddings(tmp_path)
    retriever = CatalogRetriever(
        catalog_db, embeddings_path=emb_path, book_ids_path=ids_path
    )

    # No query_embedding and no query_encoder -> must NOT mix vector spaces.
    results = retriever.search_catalog("astronomer quantum signal", query_embedding=None, top_k=3)

    assert results
    assert results[0]["hpl_index"] == 5
    assert results[0]["retrieval_mode"] == "bm25"
    assert results[0]["dense_score"] is None
    assert results[0]["bm25_score"] > 0.0


def test_rag_missing_artifacts_and_dim_mismatch(catalog_db: Path, tmp_path: Path) -> None:
    missing_emb = tmp_path / "does_not_exist.npy"
    retriever = CatalogRetriever(catalog_db, embeddings_path=missing_emb)
    assert retriever.has_embeddings is False

    results = retriever.search_catalog("Signal Beyond Orion", top_k=3)
    assert results[0]["hpl_index"] == 5
    assert results[0]["retrieval_mode"] == "bm25"

    # Real embeddings with wrong query_embedding dimension must raise ValueError.
    emb_path, ids_path = _build_dummy_embeddings(tmp_path)
    hybrid = CatalogRetriever(catalog_db, embeddings_path=emb_path, book_ids_path=ids_path)
    with pytest.raises(ValueError, match="does not match"):
        hybrid.search_catalog("orion", query_embedding=np.ones(8, dtype=np.float32))


def test_rag_exact_sqlite_metadata_prefiltering(catalog_db: Path, tmp_path: Path) -> None:
    emb_path, ids_path = _build_dummy_embeddings(tmp_path)
    retriever = CatalogRetriever(
        catalog_db, embeddings_path=emb_path, book_ids_path=ids_path
    )

    # Exact author filter must NOT match partial substring "Ada".
    assert (
        retriever.search_catalog(
            "Signal", filters={"first_author": "Ada"}, top_k=5
        )
        == []
    )

    # Exact author + mood + category filters restrict dense & BM25 results strictly.
    q_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    filtered = retriever.search_catalog(
        "synthetic",
        query_embedding=q_vec,
        filters={"first_author": "Ada Lovelace", "moods": ["mysterious"]},
        top_k=5,
    )
    ids = {r["hpl_index"] for r in filtered}
    assert ids == {5, 8}

    # Filter-only fallback when query has no keyword hits and no query_embedding.
    filter_only = retriever.search_catalog(
        "",
        query_embedding=None,
        filters={"category": "non-fiction"},
        top_k=3,
    )
    assert len(filter_only) == 3
    assert all(r["category"] == "non-fiction" for r in filter_only)
    assert all(r["retrieval_mode"] == "filter" for r in filter_only)


# ---------------------------------------------------------------------------
# Recommender tests
# ---------------------------------------------------------------------------


def test_resolve_titles_variants(catalog_db: Path, tmp_path: Path) -> None:
    model_path, id_map_path = _build_dummy_sasrec_onnx(tmp_path)
    rec = SASRecRecommender(catalog_db, model_path=model_path, id_map_path=id_map_path)

    res = rec.resolve_titles(
        [
            "Signal Beyond Orion",           # exact catalog match (eligible)
            "Signl Beyond Oron",             # fuzzy catalog match (eligible)
            "The Forgotten Observatory",     # exact pre-encoded OOS training match (eligible)
            "Synthetic Book 22",             # in SQLite, absent from SASRec ID map (ineligible)
            "Completely Unknown Novel XYZ",  # unmatched
        ]
    )

    assert len(res["matches"]) == 4
    assert res["unmatched_titles"] == ["Completely Unknown Novel XYZ"]
    assert res["matched_ids"] == [5, 5, "AMZN_OOS_001", 22]
    assert res["sasrec_eligible_ids"] == [5, 5, "AMZN_OOS_001"]

    by_query = {m["query"]: m for m in res["matches"]}
    assert by_query["Signal Beyond Orion"]["match_type"] == "exact"
    assert by_query["Signal Beyond Orion"]["sasrec_eligible"] is True
    assert by_query["Signl Beyond Oron"]["match_type"] == "fuzzy"
    assert by_query["The Forgotten Observatory"]["source"] == "out_of_catalog_training"
    assert by_query["The Forgotten Observatory"]["sasrec_eligible"] is True
    assert by_query["Synthetic Book 22"]["source"] == "catalog_unseen"
    assert by_query["Synthetic Book 22"]["sasrec_eligible"] is False

    # Zero matches case.
    empty = rec.resolve_titles(["No Such Book Anywhere"])
    assert empty["matches"] == []
    assert empty["matched_ids"] == []
    assert empty["sasrec_eligible_ids"] == []
    assert empty["unmatched_titles"] == ["No Such Book Anywhere"]


def test_recommend_skips_empty_and_unmatched_input(
    catalog_db: Path, tmp_path: Path
) -> None:
    model_path, id_map_path = _build_dummy_sasrec_onnx(tmp_path)
    rec = SASRecRecommender(catalog_db, model_path=model_path, id_map_path=id_map_path)

    empty_res = rec.recommend_from_history([], top_k=5)
    assert empty_res["status"] == "skipped"
    assert empty_res["reason"] == "no_eligible_ids"
    assert empty_res["items"] == []

    # Book 22 is in SQLite but unseen by SASRec; "BOGUS_ID" is unknown everywhere.
    ineligible_res = rec.recommend_from_history([22, "BOGUS_ID"], top_k=5)
    assert ineligible_res["status"] == "skipped"
    assert ineligible_res["reason"] == "no_eligible_ids"
    assert ineligible_res["items"] == []
    assert ineligible_res["skipped_ids"] == [22, "BOGUS_ID"]


def test_recommend_filters_seen_ids_and_enriches_rows(
    catalog_db: Path, tmp_path: Path
) -> None:
    model_path, id_map_path = _build_dummy_sasrec_onnx(tmp_path, use_sentiment=True)
    rec = SASRecRecommender(catalog_db, model_path=model_path, id_map_path=id_map_path)

    seen_ids = [1, 5, 10]
    history = [1, 5, "AMZN_OOS_001", 22, 10]  # 22 should be skipped, OOS kept
    result = rec.recommend_from_history(history, top_k=8)

    assert result["status"] == "ok"
    assert result["reason"] is None
    assert result["used_ids"] == [1, 5, "AMZN_OOS_001", 10]
    assert result["skipped_ids"] == [22]
    assert len(result["items"]) == 8

    returned_ids = [item["hpl_index"] for item in result["items"]]
    assert not (set(returned_ids) & set(seen_ids))
    assert [item["rank"] for item in result["items"]] == list(range(1, 9))
    assert all("title" in item and "mood_weights" in item and "score" in item for item in result["items"])


def test_recommend_graceful_fallback_when_weights_absent(
    catalog_db: Path, tmp_path: Path
) -> None:
    _, id_map_path = _build_dummy_sasrec_onnx(tmp_path)
    missing_model = tmp_path / "missing_model.onnx"
    rec = SASRecRecommender(catalog_db, model_path=missing_model, id_map_path=id_map_path)

    assert rec.is_ready is False
    result = rec.recommend_from_history([1, 5], top_k=5)
    assert result["status"] == "skipped"
    assert result["reason"] == "model_unavailable"
    assert result["items"] == []
    assert result["used_ids"] == [1, 5]
