"""API-level evaluation script comparing effort='low' vs effort='medium' on Archive Scout.

Place in backend/ alongside llm.py and run:
    python eval_effort.py

But store it under tests when not used.

Requires the same environment as the backend (ANTHROPIC_API_KEY or
ANTHROPIC_API_KEY_FILE, SQLite DB, rag.py, recommender.py).
"""

"""
Output verdict and comparison after run on 31/12/2026 5:10am.

Verdict:
Adopt medium as the default effort level for claude-haiku-5-5, as it matches low on reliability 
(zero errors, truncation, or skipped calls across 13 turns) and outperforms on multi-constraint 
query execution (P05, P08, and P12.2) for an incremental cost of $0.81 per 100 users 
(at 30 messages each) and 0.86 seconds per turn.

Overview of Comparison:
Across the 13 evaluated turns on claude-haiku-5-5 (MAX_TOKENS=4096, MAX_TOOL_CALLS=3), 
both low and medium recorded 0 errors, 0 max_tokens hits, 0 skipped tool calls, and identical averages 
for API calls (2.15), tool calls (1.54), and cache reads (62,356 tokens total, with 0 cache writes). 
Compared with low, medium increased average latency from 3,938.9 ms to 4,795.1 ms (+856.2 ms, +21.7%), 
total output tokens from 9,871 (759.3/turn) to 12,854 (988.8/turn, +30.2%), total thinking tokens from 
2,653 (204.1/turn) to 5,419 (416.8/turn, +104.3%), and uncached input tokens from 59,814 to 79,929 
(+33.6%, driven primarily by larger top_k/limit result sets on P05, P08, and P10), bringing total cost 
from $0.01154 ($0.000888/turn) to $0.015042 ($0.001157/turn, +30.3%) and projected 30-message monthly 
spend for 10 / 100 / 1,000 users from $0.27 / $2.66 / $26.63 to $0.35 / $3.47 / $34.71. In qualitative 
performance across the 13 turns, medium outperformed on 3 turns—1 substantial functional advantage 
(P05, retrieving the exact 3 slow-perceived, fast-plot rows after low triggered an FTS5 total=0 miss) 
and 2 minor thoroughness or formatting edges (P08, broadening "cognitive bias" to "bias" to verify 
political-commentary hits; P12.2, returning cross-author recommendations without duplicating a title in 
the author list)—while low held minor edges on 2 turns (P09, dropping plot_pace instead of the largely 
redundant category="Fiction" filter; P11, stating the 5-suggestion cap more clearly than medium's 
opening phrasing), and the remaining 8 turns (P01, P02, P03, P04, P06, P07, P10, and P12.1) were 
functional ties.
"""

from __future__ import annotations


from dotenv import load_dotenv
load_dotenv()

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import time
from typing import Any

import anthropic

try:
    import llm
except ImportError:
    from backend import llm  # type: ignore[import-not-found]


PROMPTS: list[dict[str, Any]] = [
    {
        "id": "P01",
        "turns": [
            "Recommend a cozy, atmospheric novel about found family and quiet magic in a small seaside or village setting."
        ],
    },
    {
        "id": "P02",
        "turns": [
            "Show me 5 Fiction thrillers with fast plot pacing and an especially bleak, dark emotional tone, sorted from bleakest first."
        ],
    },
    {
        "id": "P03",
        "turns": [
            "I enjoyed Piranesi and A Deadly Education. What do you suggest I read next?"
        ],
    },
    {
        "id": "P04",
        "turns": [
            "How many fast-paced Non-Fiction books are in each broad genre category?"
        ],
    },
    {
        "id": "P05",
        "turns": [
            "Find a book with slow perceived pacing but fast plot pacing that deals with marine biology or deep-sea expeditions."
        ],
    },
    {
        "id": "P06",
        "turns": [
            "I loved The Quantum Lighthouse of 2099. What should I read next?"
        ],
    },
    {
        "id": "P07",
        "turns": [
            "List books by Agatha Christie in the catalog, sorted from highest emotional intensity to lowest."
        ],
    },
    {
        "id": "P08",
        "turns": [
            "I loved Piranesi and The Secret History—recommend next reads based on both together. Separately, suggest a fast-paced Non-Fiction book about cognitive bias."
        ],
    },
    {
        "id": "P09",
        "turns": [
            "Find a Horror novel in the catalog that has slow plot pacing, high valence above 0.7, and low arousal below -0.3."
        ],
    },
    {
        "id": "P10",
        "turns": [
            "Can you suggest an analytical adventure with fast plot pacing, please? Can you suggest a book about marine biology, please? I enjoyed: Piranesi and A Deadly Education. What do you suggest I try next? I enjoyed: Creativity Inc. What do you suggest I try next?"
        ],
    },
    {
        "id": "P11",
        "turns": [
            "Recommend 8 Non-Fiction books in history and biography, and include each book's page count and Goodreads rating."
        ],
    },
    {
        "id": "P12",
        "turns": [
            "Suggest a fast-paced Sci-Fi novel.",
            "Recommend books similar to the first title you suggested, and check whether there are more books by that same author in the catalog.",
        ],
    },
]


def serialize_assistant_content(content_blocks: list[Any]) -> list[dict[str, Any]]:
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


def usage_and_cost(usage: Any) -> tuple[float, dict[str, int]]:
    """Compute Claude Haiku 5.5 list-price USD cost from an SDK Usage object."""
    inp = getattr(usage, "input_tokens", 0) or 0
    out = getattr(usage, "output_tokens", 0) or 0
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    cc_total = getattr(usage, "cache_creation_input_tokens", 0) or 0
    cc = getattr(usage, "cache_creation", None)
    write_5m = (getattr(cc, "ephemeral_5m_input_tokens", 0) or 0) if cc else 0
    write_1h = (getattr(cc, "ephemeral_1h_input_tokens", 0) or 0) if cc else 0
    if write_5m == 0 and write_1h == 0 and cc_total > 0:
        write_5m = cc_total

    out_details = getattr(usage, "output_tokens_details", None)
    thinking = (
        (getattr(out_details, "thinking_tokens", 0) or 0) if out_details else 0
    )

    prompt_total = inp + cache_read + write_5m + write_1h
    long_tier = prompt_total > 100_000
    r_in, r_w5, r_w1, r_cr, r_out = (
        (0.50, 0.625, 1.00, 0.05, 2.50)
        if long_tier
        else (0.10, 0.125, 0.20, 0.01, 0.50)
    )
    cost = (
        inp * r_in
        + write_5m * r_w5
        + write_1h * r_w1
        + cache_read * r_cr
        + out * r_out
    ) / 1_000_000.0
    return cost, {
        "input": inp,
        "cache_write_5m": write_5m,
        "cache_write_1h": write_1h,
        "cache_read": cache_read,
        "output": out,
        "thinking": thinking,
        "long_tier": int(long_tier),
    }


def summarize_tool_result(name: str, payload: dict[str, Any]) -> str:
    """Produce a compact diagnostic summary of a dispatched tool payload."""
    if payload.get("error"):
        return f"error={payload['error']!r}"
    if name == "search_books_hybrid":
        items = payload.get("results") or []
        top = [str(i.get("title", "")) for i in items[:3]]
        return f"n={len(items)} top={top}"
    if name == "query_catalog_sql":
        if "buckets" in payload:
            buckets = payload.get("buckets") or []
            return f"group_by={payload.get('group_by')} buckets={len(buckets)}"
        items = payload.get("items") or []
        total = payload.get("total")
        top = [str(i.get("title", "")) for i in items[:3]]
        return f"total={total} n={len(items)} top={top}"
    if name == "recommend_with_sasrec":
        matched = [m.get("title") for m in (payload.get("matched_seeds") or [])]
        unmatched = payload.get("unmatched_titles") or []
        recs = payload.get("recommendations") or []
        return f"status={payload.get('status')} matched={matched} unmatched={unmatched} n={len(recs)}"
    return f"keys={list(payload.keys())}"


def run_single_turn(
    *,
    client: anthropic.Anthropic,
    conn: Any,
    messages: list[dict[str, Any]],
    effort: str,
    max_tokens: int,
    show_thinking: bool,
) -> dict[str, Any]:
    conversation = [dict(m) for m in messages]
    collected_cards: list[dict[str, Any]] = []
    seen_card_keys: set[Any] = set()
    tools_used: list[str] = []
    tool_trace: list[dict[str, Any]] = []
    skipped_calls: list[str] = []
    stop_reasons: list[str | None] = []
    block_traces: list[list[str | None]] = []
    thinking_summaries: list[str] = []
    totals = {
        "input": 0,
        "cache_write_5m": 0,
        "cache_write_1h": 0,
        "cache_read": 0,
        "output": 0,
        "thinking": 0,
        "long_tier": 0,
    }
    total_cost = 0.0
    total_ms = 0.0
    api_calls = 0
    last_text = ""
    needs_final_reply = False
    error_msg: str | None = None

    thinking_cfg: dict[str, Any] = {"type": "adaptive"}
    if show_thinking:
        thinking_cfg["display"] = "summarized"

    def record_response(resp: Any, elapsed_ms: float) -> None:
        nonlocal total_cost, total_ms, api_calls
        api_calls += 1
        total_ms += elapsed_ms
        stop_reasons.append(resp.stop_reason)
        block_traces.append([getattr(b, "type", None) for b in resp.content])
        cost, tok = usage_and_cost(resp.usage)
        total_cost += cost
        for k in totals:
            totals[k] += tok[k]
        if show_thinking:
            for b in resp.content:
                if getattr(b, "type", None) == "thinking":
                    txt = (getattr(b, "thinking", "") or "").strip()
                    if txt:
                        thinking_summaries.append(txt)

    try:
        while len(tools_used) < llm.MAX_TOOL_CALLS:
            t0 = time.perf_counter()
            response = client.messages.create(
                model=llm.MODEL_NAME,
                max_tokens=max_tokens,
                system=llm.SYSTEM_BLOCKS,
                tools=llm.TOOLS,
                thinking=thinking_cfg,
                output_config={"effort": effort},
                messages=conversation,
            )
            record_response(response, (time.perf_counter() - t0) * 1000.0)

            text = llm._extract_text(response.content)
            if text:
                last_text = text

            tool_uses = [
                b for b in response.content if getattr(b, "type", None) == "tool_use"
            ]
            if response.stop_reason != "tool_use" or not tool_uses:
                if response.stop_reason == "max_tokens" and tools_used:
                    needs_final_reply = True
                break

            conversation.append(
                {
                    "role": "assistant",
                    "content": serialize_assistant_content(response.content),
                }
            )

            tool_results: list[dict[str, Any]] = []
            for tool_call in tool_uses:
                args = dict(tool_call.input or {})
                if len(tools_used) >= llm.MAX_TOOL_CALLS:
                    skipped_calls.append(tool_call.name)
                    tool_trace.append(
                        {"name": tool_call.name, "args": args, "summary": "SKIPPED_LIMIT"}
                    )
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_call.id,
                            "is_error": True,
                            "content": json.dumps(
                                {
                                    "error": (
                                        f"Tool call skipped: maximum of {llm.MAX_TOOL_CALLS} "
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
                try:
                    payload, cards = llm.dispatch_tool(tool_call.name, args, conn=conn)
                    is_err = False
                except Exception as exc:
                    payload, cards = {"error": f"{type(exc).__name__}: {exc}"}, []
                    is_err = True

                summary = summarize_tool_result(tool_call.name, payload)
                tool_trace.append({"name": tool_call.name, "args": args, "summary": summary})

                remaining = llm.MAX_TOOL_CALLS - len(tools_used)
                payload = dict(payload)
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

                result_block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": tool_call.id,
                    "content": json.dumps(payload),
                }
                if is_err:
                    result_block["is_error"] = True
                tool_results.append(result_block)

            conversation.append({"role": "user", "content": tool_results})

            if len(tools_used) >= llm.MAX_TOOL_CALLS:
                needs_final_reply = True
                break

        if needs_final_reply:
            t0 = time.perf_counter()
            final_response = client.messages.create(
                model=llm.MODEL_NAME,
                max_tokens=max_tokens,
                system=llm.SYSTEM_BLOCKS,
                tools=llm.TOOLS,
                tool_choice={"type": "none"},
                thinking=thinking_cfg,
                output_config={"effort": effort},
                messages=conversation,
            )
            record_response(final_response, (time.perf_counter() - t0) * 1000.0)
            final_text = llm._extract_text(final_response.content)
            if final_text:
                last_text = final_text
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"

    selected_cards = llm._select_cards(
        collected_cards, last_text, llm.MAX_SUGGESTION_CARDS
    )
    card_labels = [
        f"{c.get('title')} ({c.get('year', '?')})" for c in selected_cards
    ]
    return {
        "effort": effort,
        "api_calls": api_calls,
        "stop_reasons": stop_reasons,
        "blocks": block_traces,
        "latency_ms": round(total_ms, 1),
        "tokens": totals,
        "cost_usd": round(total_cost, 6),
        "tools_used": tools_used,
        "skipped_calls": skipped_calls,
        "tool_trace": tool_trace,
        "cards": card_labels,
        "reply": last_text,
        "thinking_summaries": thinking_summaries,
        "error": error_msg,
    }


def _truncate(text: str, limit: int = 1200) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[:limit] + "...[truncated]"


def summarize_effort(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows) or 1
    avg_cost = sum(r["cost_usd"] for r in rows) / n
    return {
        "turns": len(rows),
        "errors": sum(1 for r in rows if r["error"]),
        "max_tokens_hits": sum(1 for r in rows if "max_tokens" in r["stop_reasons"]),
        "avg_api_calls": round(sum(r["api_calls"] for r in rows) / n, 2),
        "avg_tools_used": round(sum(len(r["tools_used"]) for r in rows) / n, 2),
        "total_skipped_tools": sum(len(r["skipped_calls"]) for r in rows),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 1),
        "total_output_tokens": sum(r["tokens"]["output"] for r in rows),
        "avg_output_tokens": round(sum(r["tokens"]["output"] for r in rows) / n, 1),
        "total_thinking_tokens": sum(r["tokens"]["thinking"] for r in rows),
        "avg_thinking_tokens": round(sum(r["tokens"]["thinking"] for r in rows) / n, 1),
        "total_cache_write": sum(
            r["tokens"]["cache_write_5m"] + r["tokens"]["cache_write_1h"] for r in rows
        ),
        "total_cache_read": sum(r["tokens"]["cache_read"] for r in rows),
        "long_tier_calls": sum(r["tokens"]["long_tier"] for r in rows),
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
        "avg_cost_per_turn_usd": round(avg_cost, 6),
        "est_30_msg_x_10_users_usd": round(avg_cost * 300, 2),
        "est_30_msg_x_100_users_usd": round(avg_cost * 3000, 2),
        "est_30_msg_x_1000_users_usd": round(avg_cost * 30000, 2),
    }


def print_report(
    *,
    meta: dict[str, Any],
    results_by_effort: dict[str, list[dict[str, Any]]],
    summaries: dict[str, dict[str, Any]],
) -> None:
    print("=== PASTE START ===")
    print(
        f"MODEL={meta['model']} MAX_TOKENS={meta['max_tokens']} "
        f"MAX_TOOL_CALLS={meta['max_tool_calls']} TS={meta['timestamp']}"
    )
    print("\n--- SUMMARY ---")
    header = (
        f"{'effort':<7} {'turns':>5} {'err':>3} {'maxT':>4} {'calls':>5} {'tools':>5} "
        f"{'skip':>4} {'ms':>7} {'out/t':>6} {'thk/t':>6} {'$/turn':>8} "
        f"{'10u*30':>7} {'100u*30':>8} {'1000u*30':>9}"
    )
    print(header)
    for eff, s in summaries.items():
        print(
            f"{eff:<7} {s['turns']:>5} {s['errors']:>3} {s['max_tokens_hits']:>4} "
            f"{s['avg_api_calls']:>5.2f} {s['avg_tools_used']:>5.2f} {s['total_skipped_tools']:>4} "
            f"{s['avg_latency_ms']:>7.1f} {s['avg_output_tokens']:>6.1f} {s['avg_thinking_tokens']:>6.1f} "
            f"{s['avg_cost_per_turn_usd']:>8.5f} "
            f"${s['est_30_msg_x_10_users_usd']:>6.2f} "
            f"${s['est_30_msg_x_100_users_usd']:>7.2f} "
            f"${s['est_30_msg_x_1000_users_usd']:>8.2f}"
        )

    for eff, rows in results_by_effort.items():
        print(f"\n--- DETAILS ({eff}) ---")
        for r in rows:
            t = r["tokens"]
            cw = t["cache_write_5m"] + t["cache_write_1h"]
            print(
                f"[{r['turn_id']} | {eff}] stop={r['stop_reasons']} ms={r['latency_ms']} "
                f"in={t['input']} cw={cw} cr={t['cache_read']} "
                f"out={t['output']} think={t['thinking']} cost=${r['cost_usd']:.5f}"
            )
            if r["error"]:
                print(f"  ERROR: {r['error']}")
            if r["tool_trace"]:
                for tr in r["tool_trace"]:
                    args_str = json.dumps(tr["args"], ensure_ascii=False)
                    print(f"  tool: {tr['name']}({args_str}) -> {tr['summary']}")
            else:
                print("  tool: NONE")
            print(f"  cards({len(r['cards'])}): {' | '.join(r['cards']) or 'NONE'}")
            print(f"  reply: {_truncate(r['reply'])}")
            if r["thinking_summaries"]:
                print(
                    f"  thinking: {_truncate(' || '.join(r['thinking_summaries']), 400)}"
                )
    print("=== PASTE END ===")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efforts", nargs="+", default=["low", "medium"])
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--prompts", nargs="*", help="Subset of IDs, e.g. P04 P09 P10")
    parser.add_argument("--show-thinking", action="store_true")
    parser.add_argument("--out", default="eval_effort_results.json")
    args = parser.parse_args()

    selected_ids = {p.upper() for p in args.prompts} if args.prompts else None
    prompts = [p for p in PROMPTS if not selected_ids or p["id"] in selected_ids]
    if not prompts:
        raise SystemExit(f"No prompts matched: {args.prompts}")

    # max_retries=0 keeps latency measurements unpolluted by silent retries.
    client = anthropic.Anthropic(
        api_key=llm.resolve_anthropic_api_key(),
        max_retries=0,
    )

    results_by_effort: dict[str, list[dict[str, Any]]] = {}
    with closing(llm.connect_ro()) as conn:
        for effort in args.efforts:
            effort_rows: list[dict[str, Any]] = []
            for item in prompts:
                pid = item["id"]
                turns = item["turns"]
                # Mirror ChatPage.jsx: carry only {role, content} across user turns.
                history: list[dict[str, Any]] = []
                for idx, user_text in enumerate(turns, start=1):
                    turn_id = pid if len(turns) == 1 else f"{pid}.{idx}"
                    history.append({"role": "user", "content": user_text})
                    res = run_single_turn(
                        client=client,
                        conn=conn,
                        messages=history,
                        effort=effort,
                        max_tokens=args.max_tokens,
                        show_thinking=args.show_thinking,
                    )
                    res["turn_id"] = turn_id
                    res["prompt"] = user_text
                    effort_rows.append(res)
                    history.append({"role": "assistant", "content": res["reply"]})
            results_by_effort[effort] = effort_rows

    summaries = {eff: summarize_effort(rows) for eff, rows in results_by_effort.items()}
    meta = {
        "model": llm.MODEL_NAME,
        "max_tokens": args.max_tokens,
        "max_tool_calls": llm.MAX_TOOL_CALLS,
        "show_thinking": args.show_thinking,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(
            {"meta": meta, "summaries": summaries, "results": results_by_effort},
            fh,
            indent=2,
            ensure_ascii=False,
        )

    print_report(meta=meta, results_by_effort=results_by_effort, summaries=summaries)
    print(f"\nSaved full JSON to {args.out}")


if __name__ == "__main__":
    main()