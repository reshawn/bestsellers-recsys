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
import re
import sqlite3
from typing import Any

import anthropic

try:
    from .build_db import ALLOWED_COLUMNS, ALLOWED_MOODS
    from .db import _parse_mood_dict, connect_ro, group_books, query_books
except ImportError:
    from build_db import ALLOWED_COLUMNS, ALLOWED_MOODS
    from db import _parse_mood_dict, connect_ro, group_books, query_books

MODEL_NAME = "claude-haiku-5-5"
MAX_TOKENS = 4096
EFFORT_LEVEL = "medium"
MAX_TOOL_CALLS = 3
MAX_TOOL_LIMIT = 20
MAX_SUGGESTION_CARDS = 5

AGGREGATABLE_COLUMNS: frozenset[str] = frozenset(
    {"category", "cat8_single", "cat100_single", "perceived_pace", "plot_pace"}
)

SYSTEM_PROMPT = (
    "You are a concise, grounded assistant for the NYT Bestsellers catalog. "
    "Answer strictly from tool results returned in this conversation. "
    "Tool outputs from earlier user turns are omitted from message history, so do not "
    "claim a previous assistant reply was unverified or fabricated solely because its "
    "earlier tool records are absent; still call tools for any new lookups, "
    "recommendations, or verification requested in the current turn. "
    "Never fabricate book titles, authors, publication years, moods, or other metadata. "
    "Cite book titles and, when present in tool output, their first NYT bestseller list "
    "appearance date (labeled as bestseller list appearance, not publication year). "
    f"You have a maximum of {MAX_TOOL_CALLS} total tool calls per turn across all "
    "rounds (parallel calls count individually). Prioritize the most essential queries "
    "and combine filters or seed titles into fewer calls when possible. "
    f"When recommending or listing books, present at most {MAX_SUGGESTION_CARDS} "
    "suggestions so your reply matches the displayed cards, using exact titles from "
    "tool output. "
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

CATEGORY_VALUES: tuple[str, ...] = ("Fiction", "Non-Fiction")
PACE_VALUES: tuple[str, ...] = ("Fast", "Medium", "Slow")
CAT8_VALUES: tuple[str, ...] = (
    "Contemporary/general",
    "Fantasy",
    "Historical",
    "Horror",
    "Mystery",
    "Romance",
    "Sci-fi",
    "Thriller",
    "Arts, Literature, & Media",
    "Economics, Business, & Finance",
    "History & Biography",
    "Medicine, Health, & Psychology",
    "Philosophy, Religion, & Mythology",
    "Practical Arts, Recreation, & Reference",
    "Science, Mathematics, & Technology",
    "Society, Politics, & Law",
)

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
                "q": {
                    "type": "string",
                    "description": (
                        "Optional keyword search across title, author, and description. "
                        "Applies literal AND matching to all words; do not use OR or boolean operators."
                        "Use search_books_hybrid for broad topical or multi-term concept searches."
                    ),
                },
                "moods": {
                    "type": "array",
                    "items": {"type": "string", "enum": sorted(ALLOWED_MOODS)},
                    "description": (
                        "Mood filters; multiple moods use AND matching (books must have all listed moods)."
                    ),
                },
                "category": {
                    "type": "string",
                    "enum": list(CATEGORY_VALUES),
                },
                "cat8_single": {
                    "type": "string",
                    "enum": list(CAT8_VALUES),
                    "description": "Broad genre/category using the exact allowlisted values.",
                },
                "cat100_single": {
                    "type": "string",
                    "description": (
                        "Exact fine-grained subcategory (158 distinct values). Prefer "
                        "cat8_single or search_books_hybrid unless the exact stored string is known."
                    ),
                },
                "perceived_pace": {
                    "type": "string",
                    "enum": list(PACE_VALUES),
                },
                "plot_pace": {
                    "type": "string",
                    "enum": list(PACE_VALUES),
                },
                "first_author": {
                    "type": "string",
                    "description": "Substring match in 'First Last' order.",
                },
                "valence_min": {
                    "type": "number",
                    "description": "Minimum emotional valence (dataset range: -0.9 to 0.85).",
                },
                "valence_max": {
                    "type": "number",
                    "description": "Maximum emotional valence (dataset range: -0.9 to 0.85).",
                },
                "arousal_min": {
                    "type": "number",
                    "description": "Minimum arousal/intensity (dataset range: -0.6 to 0.85).",
                },
                "arousal_max": {
                    "type": "number",
                    "description": "Maximum arousal/intensity (dataset range: -0.6 to 0.85).",
                },
                "sort_by": {
                    "type": "string",
                    "enum": sorted((*ALLOWED_COLUMNS, "relevance")),
                    "description": (
                        "Sort field. Omit when using q to default to FTS5 relevance "
                        "ranking; omit without q to default to hpl_index."
                    ),
                },
                "sort_dir": {
                    "type": "string",
                    "enum": ["asc", "desc"],
                    "default": "asc",
                },
                "group_by": {
                    "type": "string",
                    "enum": sorted(AGGREGATABLE_COLUMNS),
                    "description": "Optional column to return counts grouped by, respecting any filters provided.",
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
    "first_list_appearance",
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


def _run_query_catalog_sql(
    conn: sqlite3.Connection, tool_input: dict[str, Any]
) -> dict[str, Any]:
    """Execute allowlisted SQLite filters or a filtered group-by count aggregation."""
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

    group_by = tool_input.get("group_by")
    if group_by is not None:
        if group_by not in AGGREGATABLE_COLUMNS:
            return {"error": f"Invalid group_by column: {group_by!r}"}
        try:
            result = group_books(
                conn,
                group_by=group_by,
                limit=MAX_TOOL_LIMIT,
                q=tool_input.get("q"),
                moods=moods,
                filters=filters,
                valence_min=tool_input.get("valence_min"),
                valence_max=tool_input.get("valence_max"),
                arousal_min=tool_input.get("arousal_min"),
                arousal_max=tool_input.get("arousal_max"),
            )
            applied = {
                k: v
                for k, v in {
                    **filters,
                    "q": tool_input.get("q"),
                    "moods": moods,
                    "valence_min": tool_input.get("valence_min"),
                    "valence_max": tool_input.get("valence_max"),
                    "arousal_min": tool_input.get("arousal_min"),
                    "arousal_max": tool_input.get("arousal_max"),
                }.items()
                if v not in (None, "", [])
            }
            if applied:
                result["applied_filters"] = applied
            return result
        except ValueError as exc:
            return {"error": str(exc)}

    try:
        return query_books(
            conn,
            page=1,
            page_size=limit,
            sort_by=tool_input.get("sort_by"),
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

        try:
            try:
                from . import recommender
            except ImportError:
                import recommender  # type: ignore[import-not-found]
        except ImportError:
            return {
                "recommendations": [],
                "error": "SASRec recommender module (recommender.py) is not available.",
            }, []

        rec = recommender.get_recommender()
        resolved = rec.resolve_titles(raw_titles)
        if not resolved["matches"]:
            return {
                "matched_seeds": [],
                "unmatched_titles": resolved["unmatched_titles"],
                "recommendations": [],
                "message": (
                    "No matching books were found in the catalog. "
                    "Ask the user to clarify exact book titles before recommending."
                ),
            }, []

        rec_payload = rec.recommend_from_history(resolved["matched_ids"], top_k=top_k)
        recommendations = list(rec_payload.get("items", []))
        payload = {
            "status": rec_payload.get("status"),
            "reason": rec_payload.get("reason"),
            "matched_seeds": [
                {
                    "id": m["id"],
                    "title": m["title"],
                    "sasrec_eligible": m["sasrec_eligible"],
                }
                for m in resolved["matches"]
            ],
            "unmatched_titles": resolved["unmatched_titles"],
            "used_ids": rec_payload.get("used_ids", []),
            "skipped_ids": rec_payload.get("skipped_ids", []),
            "recommendations": recommendations,
        }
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
    return "\n\n".join(parts).strip()


def _serialize_assistant_content(content_blocks: list[Any]) -> list[dict[str, Any]]:
    """Preserve text, tool_use, thinking (with signature), and redacted_thinking verbatim."""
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
        elif btype == "thinking":
            item: dict[str, Any] = {
                "type": "thinking",
                "thinking": getattr(block, "thinking", "") or "",
            }
            sig = getattr(block, "signature", None)
            if sig is not None:
                item["signature"] = sig
            serialized.append(item)
        elif btype == "redacted_thinking":
            serialized.append(
                {
                    "type": "redacted_thinking",
                    "data": getattr(block, "data", ""),
                }
            )
    return serialized

def _normalize_for_match(text: str) -> str:
    return re.sub(r"[\W_]+", " ", text.lower()).strip()

def _select_cards(
    cards: list[dict[str, Any]], reply_text: str, limit: int
) -> list[dict[str, Any]]:
    """Prioritize cards cited in reply_text (in mention order), then cap to limit."""
    if limit <= 0 or not cards:
        return []
    if not reply_text:
        return cards[:limit]

    norm_reply = _normalize_for_match(reply_text)
    cited: list[tuple[int, int, int, dict[str, Any]]] = []
    uncited: list[dict[str, Any]] = []
    for idx, card in enumerate(cards):
        title = _normalize_for_match(str(card.get("title") or ""))
        match = (
            re.search(rf"(?<!\w){re.escape(title)}(?!\w)", norm_reply)
            if title
            else None
        )
        if match:
            cited.append((match.start(), -len(title), idx, card))
        else:
            uncited.append(card)

    cited.sort(key=lambda item: (item[0], item[1], item[2]))
    return ([card for _, _, _, card in cited] + uncited)[:limit]


HYDRATE_COLUMNS = (
    "hpl_index",
    "mood_weights_json",
    "writing_style",
    "author_experience",
    "cat100_single",
    "description"
)

DISPLAY_FIELDS = (
    *CARD_FIELDS,
    "mood_weights",
    "cat100_single",
    "writing_style",
    "author_experience",
    "description"
)


def _hydrate_cards(
    cards: list[dict[str, Any]],
    conn: sqlite3.Connection | None = None,
) -> list[dict[str, Any]]:
    """Attach display-only metadata from SQLite strictly to final selected cards."""
    ids = [c["hpl_index"] for c in cards if c.get("hpl_index") is not None]
    if not ids:
        return cards

    placeholders = ", ".join("?" for _ in ids)
    sql = (
        f"SELECT {', '.join(HYDRATE_COLUMNS)} FROM books "
        f"WHERE hpl_index IN ({placeholders})"
    )
    if conn is not None:
        rows = conn.execute(sql, ids).fetchall()
    else:
        with closing(connect_ro()) as ro_conn:
            rows = ro_conn.execute(sql, ids).fetchall()

    by_id: dict[Any, dict[str, Any]] = {}
    for row in rows:
        item = dict(row)
        item["mood_weights"] = _parse_mood_dict(item.pop("mood_weights_json", None))
        by_id[item["hpl_index"]] = item

    hydrated: list[dict[str, Any]] = []
    for card in cards:
        merged = {**card, **by_id.get(card.get("hpl_index"), {})}
        hydrated.append(
            {
                k: merged[k]
                for k in DISPLAY_FIELDS
                if k in merged and merged[k] is not None
            }
        )
    return hydrated
    
def run_chat(
    messages: list[dict[str, Any]],
    *,
    client: Any | None = None,
    conn: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    """Run grounded tool-calling chat with prompt caching and a hard tool-call budget."""
    llm_client = client if client is not None else get_anthropic_client()
    conversation = [dict(m) for m in messages]
    collected_cards: list[dict[str, Any]] = []
    seen_card_keys: set[Any] = set()
    tools_used: list[str] = []
    last_text = ""
    last_stop_reason: str | None = None
    needs_final_reply = False

    while len(tools_used) < MAX_TOOL_CALLS:
        response = llm_client.messages.create(
            model=MODEL_NAME,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_BLOCKS,
            tools=TOOLS,
            thinking={"type": "adaptive"},
            output_config={"effort": EFFORT_LEVEL},
            messages=conversation,
        )
        last_stop_reason = response.stop_reason
        block_types = [getattr(b, "type", None) for b in response.content]
        print(
            "\n\nMODEL RESPONSE:",
            f"stop_reason={last_stop_reason}",
            f"blocks={block_types}",
            f"usage={getattr(response, 'usage', None)}",
        )

        text = _extract_text(response.content)
        if text:
            last_text = text

        tool_uses = [
            b for b in response.content if getattr(b, "type", None) == "tool_use"
        ]
        if response.stop_reason != "tool_use" or not tool_uses:
            if response.stop_reason == "max_tokens" and tools_used:
                # Do not append a truncated assistant turn; summarize completed tool results.
                needs_final_reply = True
            break

        conversation.append(
            {
                "role": "assistant",
                "content": _serialize_assistant_content(response.content),
            }
        )

        print("\n\nTOOL USES:")
        print(tool_uses)
        tool_results: list[dict[str, Any]] = []
        for tool_call in tool_uses:
            if len(tools_used) >= MAX_TOOL_CALLS:
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_call.id,
                        "is_error": True,
                        "content": json.dumps(
                            {
                                "error": (
                                    f"Tool call skipped: maximum of {MAX_TOOL_CALLS} "
                                    "tool calls per turn reached. Answer now using "
                                    "the completed results."
                                ),
                                "tool_calls_remaining": 0,
                            }
                        ),
                    }
                )
                continue

            tools_used.append(tool_call.name)
            payload, cards = dispatch_tool(
                tool_call.name, dict(tool_call.input or {}), conn=conn
            )
            remaining = MAX_TOOL_CALLS - len(tools_used)
            payload["tool_calls_remaining"] = remaining
            if remaining == 0:
                payload["note"] = (
                    "Tool-call limit reached. Answer now using the tool results gathered so far."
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
            print("\n\nTOOL PAYLOAD:")
            print(payload)

        conversation.append({"role": "user", "content": tool_results})

        if len(tools_used) >= MAX_TOOL_CALLS:
            needs_final_reply = True
            break

    if needs_final_reply:
        try:
            final_response = llm_client.messages.create(
                model=MODEL_NAME,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_BLOCKS,
                tools=TOOLS,
                tool_choice={"type": "none"},
                thinking={"type": "adaptive"},
                output_config={"effort": EFFORT_LEVEL},
                messages=conversation,
            )
            print("\n\nFINAL RESPONSE:", final_response.stop_reason, final_response.content)
        except Exception as exc:
            print("\n\nFINAL RESPONSE ERROR:", type(exc).__name__, exc)
            raise
        final_text = _extract_text(final_response.content)
        if final_text:
            last_text = final_text

        if not last_text:
            last_text = (
                "I reached the tool-call limit for this turn before generating a summary. "
                "Here are the closest catalog matches found so far."
                if collected_cards
                else "I reached the tool-call limit for this turn without producing a final reply. Please try a narrower query."
            )

    if not last_text:
        if last_stop_reason == "max_tokens":
            last_text = (
                "This prompt exceeded the response limit before catalog tools could finish. "
                "Please break it into a smaller or more specific question."
            )
        elif last_stop_reason == "refusal":
            last_text = "I cannot fulfill this request. Please try rephrasing it."
        else:
            last_text = (
                "I'm sorry. Something went wrong, and I'm not sure what."
            )

    selected = _select_cards(collected_cards, last_text, MAX_SUGGESTION_CARDS)
    return {
        "reply": last_text,
        "book_cards": _hydrate_cards(selected, conn=conn),
        "tools_used": tools_used,
        "model": MODEL_NAME,
    }