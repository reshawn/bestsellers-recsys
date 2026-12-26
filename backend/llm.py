"""Grounded chatbot orchestration using the Anthropic SDK (claude-haiku-5-5).

Cloud Run secret binding (no extra runtime code needed):
  gcloud run services update <SERVICE_NAME> \\
    --region <REGION> \\
    --update-secrets=ANTHROPIC_API_KEY=ANTHROPIC_API_KEY:latest

Grant least-privilege IAM to the Cloud Run runtime service account:
  gcloud secrets add-iam-policy-binding ANTHROPIC_API_KEY \\
    --member="serviceAccount:<RUNTIME_SA_EMAIL>" \\
    --role="roles/secretmanager.secretAccessor"
"""

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

import anthropic

try:
    from .build_db import ALLOWED_COLUMNS, ALLOWED_MOODS
    from .db import connect_ro, query_books
except ImportError:
    from build_db import ALLOWED_COLUMNS, ALLOWED_MOODS
    from db import connect_ro, query_books

MODEL_NAME = "claude-haiku-5-5"
MAX_TOKENS = 800
MAX_TOOL_ROUNDS = 3
MAX_TOOL_LIMIT = 20

AGGREGATABLE_COLUMNS: frozenset[str] = frozenset(
    {"category", "cat8_single", "cat100_single", "perceived_pace", "plot_pace"}
)

SYSTEM_PROMPT = (
    "You are a concise, grounded assistant for the NYT Bestsellers catalog. "
    "Answer strictly from tool results returned in this conversation. "
    "Never fabricate book titles, authors, publication years, moods, or other metadata. "
    "Cite book titles and publication years cleanly when present in tool output. "
    "If no valid catalog match exists, state that clearly. "
    "For recommendations based on books the user enjoyed, call recommend_with_sasrec "
    "with the mentioned title(s) so IDs are verified first; if zero valid titles match, "
    "ask the user to clarify exact titles."
)

SYSTEM_BLOCKS: list[dict[str, Any]] = [
    {
        "type": "text",
        "text": SYSTEM_PROMPT,
        "cache_control": {"type": "ephemeral"},
    }
]

TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_books_hybrid",
        "description": (
            "Search the bestsellers catalog semantically and lexically for thematic, "
            "mood-based, plot, or free-text queries."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language search query describing themes, plot, or vibe.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of results to return (1-20).",
                    "default": 8,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "query_catalog_sql",
        "description": (
            "Run structured, allowlisted filters or group-by aggregations against the "
            "read-only SQLite bestsellers catalog."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "q": {"type": "string", "description": "Optional keyword filter."},
                "moods": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": f"Mood filters (allowlist: {', '.join(sorted(ALLOWED_MOODS))}).",
                },
                "category": {"type": "string"},
                "cat8_single": {"type": "string"},
                "cat100_single": {"type": "string"},
                "perceived_pace": {"type": "string"},
                "plot_pace": {"type": "string"},
                "first_author": {"type": "string"},
                "valence_min": {"type": "number"},
                "valence_max": {"type": "number"},
                "arousal_min": {"type": "number"},
                "arousal_max": {"type": "number"},
                "sort_by": {
                    "type": "string",
                    "enum": sorted(ALLOWED_COLUMNS),
                    "default": "hpl_index",
                },
                "sort_dir": {
                    "type": "string",
                    "enum": ["asc", "desc"],
                    "default": "asc",
                },
                "group_by": {
                    "type": "string",
                    "enum": sorted(AGGREGATABLE_COLUMNS),
                    "description": "Optional column to return counts grouped by.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max rows to return (1-20).",
                    "default": 10,
                },
            },
        },
    },
    {
        "name": "recommend_with_sasrec",
        "description": (
            "Recommend next bestsellers using SASRec from one or more book titles the user "
            "has read or enjoyed. Titles are resolved against the catalog first."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "seed_titles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "One or more book titles mentioned by the user.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of recommendations to return (1-20).",
                    "default": 8,
                },
            },
            "required": ["seed_titles"],
        },
        # Place ephemeral cache marker on the last tool so the full tool list is cached.
        "cache_control": {"type": "ephemeral"},
    },
]

CARD_FIELDS = (
    "hpl_index",
    "title",
    "first_author",
    "category",
    "cat8_single",
    "perceived_pace",
    "plot_pace",
    "valence",
    "arousal",
    "year",
)


def resolve_anthropic_api_key() -> str:
    """Resolve ANTHROPIC_API_KEY from env, or optional ANTHROPIC_API_KEY_FILE fallback."""
    env_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if env_key:
        return env_key

    key_file = os.environ.get("ANTHROPIC_API_KEY_FILE", "").strip()
    if key_file:
        path = Path(key_file)
        if not path.is_file():
            raise RuntimeError(
                f"ANTHROPIC_API_KEY_FILE points to missing file: {key_file}"
            )
        file_key = path.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
        raise RuntimeError(f"ANTHROPIC_API_KEY_FILE is empty: {key_file}")

    raise RuntimeError(
        "Missing Anthropic API key: set ANTHROPIC_API_KEY (recommended via Cloud Run "
        "Secret Manager binding) or ANTHROPIC_API_KEY_FILE."
    )


def get_anthropic_client() -> anthropic.Anthropic:
    """Create a direct Anthropic SDK client using the resolved API key."""
    return anthropic.Anthropic(api_key=resolve_anthropic_api_key())


def _compact_card(book: dict[str, Any]) -> dict[str, Any] | None:
    """Project a book dict to the compact card payload returned to the client."""
    title = book.get("title")
    if not title:
        return None
    card = {k: book[k] for k in CARD_FIELDS if k in book and book[k] is not None}
    return card if "hpl_index" in card or "title" in card else None


def _run_search_books_hybrid(query: str, top_k: int) -> dict[str, Any]:
    """Delegate thematic/semantic search to backend/rag.py when present."""
    try:
        try:
            from . import rag
        except ImportError:
            import rag  # type: ignore[import-not-found]
    except ImportError:
        return {
            "query": query,
            "results": [],
            "error": "Hybrid search module (rag.py) is not available.",
        }
    results = rag.search_books_hybrid(query, top_k=top_k)
    return {"query": query, "results": list(results)}


def _run_recommend_with_sasrec(seed_ids: list[int], top_k: int) -> dict[str, Any]:
    """Delegate sequential recommendations to backend/sasrec.py when present."""
    try:
        try:
            from . import sasrec
        except ImportError:
            import sasrec  # type: ignore[import-not-found]
    except ImportError:
        return {
            "recommendations": [],
            "error": "SASRec recommender module (sasrec.py) is not available.",
        }
    recs = sasrec.recommend_from_ids(seed_ids, top_k=top_k)
    return {"recommendations": list(recs)}


def _resolve_seed_titles(
    conn: sqlite3.Connection, seed_titles: list[str]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Resolve user-supplied book titles to catalog rows using exact then FTS lookup."""
    matched: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    unmatched: list[str] = []

    for raw_title in seed_titles:
        title = str(raw_title).strip()
        if not title:
            continue

        row = conn.execute(
            "SELECT hpl_index, title, first_author, category, cat8_single, "
            "perceived_pace, plot_pace, valence, arousal "
            "FROM books WHERE LOWER(title) = LOWER(?) LIMIT 1",
            (title,),
        ).fetchone()

        if row is not None:
            item = dict(row)
        else:
            fallback = query_books(conn, q=title, page=1, page_size=1)
            item = fallback["items"][0] if fallback["items"] else None

        if item is None:
            unmatched.append(title)
            continue

        book_id = int(item["hpl_index"])
        if book_id not in seen_ids:
            seen_ids.add(book_id)
            matched.append(item)

    return matched, unmatched


def _run_query_catalog_sql(
    conn: sqlite3.Connection, tool_input: dict[str, Any]
) -> dict[str, Any]:
    """Execute allowlisted SQLite filters or a simple group-by count aggregation."""
    group_by = tool_input.get("group_by")
    if group_by is not None:
        if group_by not in AGGREGATABLE_COLUMNS:
            return {"error": f"Invalid group_by column: {group_by!r}"}
        col = ALLOWED_COLUMNS[group_by]
        rows = conn.execute(
            f"SELECT {col} AS value, COUNT(*) AS count "
            f"FROM books GROUP BY {col} ORDER BY count DESC, value ASC LIMIT ?",
            (MAX_TOOL_LIMIT,),
        ).fetchall()
        return {
            "group_by": group_by,
            "buckets": [{"value": r["value"], "count": r["count"]} for r in rows],
        }

    limit = max(1, min(int(tool_input.get("limit", 10)), MAX_TOOL_LIMIT))
    filters = {
        k: tool_input.get(k)
        for k in (
            "category",
            "cat8_single",
            "cat100_single",
            "perceived_pace",
            "plot_pace",
            "first_author",
        )
        if tool_input.get(k) not in (None, "")
    }
    moods = tool_input.get("moods")
    if isinstance(moods, str):
        moods = [moods]

    try:
        return query_books(
            conn,
            page=1,
            page_size=limit,
            sort_by=str(tool_input.get("sort_by") or "hpl_index"),
            sort_dir=str(tool_input.get("sort_dir") or "asc"),
            q=tool_input.get("q"),
            moods=moods,
            filters=filters,
            valence_min=tool_input.get("valence_min"),
            valence_max=tool_input.get("valence_max"),
            arousal_min=tool_input.get("arousal_min"),
            arousal_max=tool_input.get("arousal_max"),
        )
    except ValueError as exc:
        return {"error": str(exc)}


def dispatch_tool(
    name: str,
    tool_input: dict[str, Any],
    conn: sqlite3.Connection | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute one LLM tool call and return (json_payload, extracted_book_cards)."""
    if name == "search_books_hybrid":
        query = str(tool_input.get("query", "")).strip()
        if not query:
            return {"error": "query is required", "results": []}, []
        top_k = max(1, min(int(tool_input.get("top_k", 8)), MAX_TOOL_LIMIT))
        payload = _run_search_books_hybrid(query, top_k)
        cards = [
            c
            for item in payload.get("results", [])
            if isinstance(item, dict) and (c := _compact_card(item)) is not None
        ]
        return payload, cards

    if name == "query_catalog_sql":
        if conn is not None:
            payload = _run_query_catalog_sql(conn, tool_input)
        else:
            with closing(connect_ro()) as ro_conn:
                payload = _run_query_catalog_sql(ro_conn, tool_input)
        cards = [
            c
            for item in payload.get("items", [])
            if isinstance(item, dict) and (c := _compact_card(item)) is not None
        ]
        return payload, cards

    if name == "recommend_with_sasrec":
        raw_titles = tool_input.get("seed_titles") or []
        if not isinstance(raw_titles, list):
            return {"error": "seed_titles must be a list of strings"}, []
        top_k = max(1, min(int(tool_input.get("top_k", 8)), MAX_TOOL_LIMIT))

        if conn is not None:
            matched, unmatched = _resolve_seed_titles(conn, raw_titles)
        else:
            with closing(connect_ro()) as ro_conn:
                matched, unmatched = _resolve_seed_titles(ro_conn, raw_titles)

        if not matched:
            return {
                "matched_seeds": [],
                "unmatched_titles": unmatched,
                "recommendations": [],
                "message": (
                    "No matching books were found in the catalog. "
                    "Ask the user to clarify exact book titles before recommending."
                ),
            }, []

        seed_ids = [int(b["hpl_index"]) for b in matched]
        rec_payload = _run_recommend_with_sasrec(seed_ids, top_k)
        recommendations = rec_payload.get("recommendations", [])
        payload = {
            "matched_seeds": [
                {"hpl_index": b["hpl_index"], "title": b["title"]} for b in matched
            ],
            "unmatched_titles": unmatched,
            "recommendations": recommendations,
        }
        if "error" in rec_payload:
            payload["error"] = rec_payload["error"]
        cards = [
            c
            for item in recommendations
            if isinstance(item, dict) and (c := _compact_card(item)) is not None
        ]
        return payload, cards

    return {"error": f"Unknown tool: {name!r}"}, []


def _extract_text(content_blocks: list[Any]) -> str:
    parts = [
        block.text
        for block in content_blocks
        if getattr(block, "type", None) == "text" and getattr(block, "text", None)
    ]
    return "\n".join(parts).strip()


def _serialize_assistant_content(content_blocks: list[Any]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for block in content_blocks:
        btype = getattr(block, "type", None)
        if btype == "text":
            serialized.append({"type": "text", "text": block.text})
        elif btype == "tool_use":
            serialized.append(
                {
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": dict(block.input or {}),
                }
            )
    return serialized


def run_chat(
    messages: list[dict[str, Any]],
    *,
    client: Any | None = None,
    conn: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    """Run grounded tool-calling chat with prompt caching and bounded iterations."""
    llm_client = client if client is not None else get_anthropic_client()
    conversation = [dict(m) for m in messages]
    collected_cards: list[dict[str, Any]] = []
    seen_card_keys: set[Any] = set()
    tools_used: list[str] = []
    last_text = ""

    for _round in range(MAX_TOOL_ROUNDS):
        response = llm_client.messages.create(
            model=MODEL_NAME,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_BLOCKS,
            tools=TOOLS,
            messages=conversation,
        )

        text = _extract_text(response.content)
        if text:
            last_text = text

        tool_uses = [
            b for b in response.content if getattr(b, "type", None) == "tool_use"
        ]
        if response.stop_reason != "tool_use" or not tool_uses:
            break

        conversation.append(
            {
                "role": "assistant",
                "content": _serialize_assistant_content(response.content),
            }
        )

        tool_results: list[dict[str, Any]] = []
        for tool_call in tool_uses:
            tools_used.append(tool_call.name)
            payload, cards = dispatch_tool(
                tool_call.name, dict(tool_call.input or {}), conn=conn
            )
            for card in cards:
                key = card.get("hpl_index", card.get("title"))
                if key not in seen_card_keys:
                    seen_card_keys.add(key)
                    collected_cards.append(card)
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_call.id,
                    "content": json.dumps(payload),
                }
            )

        conversation.append({"role": "user", "content": tool_results})

    if not last_text:
        last_text = (
            "I reached the tool-call limit before completing a summary. "
            "Please refine your question or try again."
        )

    return {
        "reply": last_text,
        "book_cards": collected_cards,
        "tools_used": tools_used,
        "model": MODEL_NAME,
    }
