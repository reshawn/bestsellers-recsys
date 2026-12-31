"""Minimal FastAPI service exposing the read-only bestsellers catalog."""

from dotenv import load_dotenv
load_dotenv()

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
import os
from typing import Any, Literal


from uuid import uuid4
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from .rag import warmup_retriever
except ImportError:
    from rag import warmup_retriever

try:
    from .auth_store import (
        check_and_increment_quota,
        get_firestore_client,
        log_chat_turn,
        verify_firebase_token,
        write_user_profile,
    )
    from .db import (
        MAX_PAGE_SIZE,
        connect_ro,
        get_book,
        get_health,
        get_moods,
        query_books,
    )
    from .llm import run_chat
except ImportError:
    from auth_store import (
        check_and_increment_quota,
        get_firestore_client,
        log_chat_turn,
        verify_firebase_token,
        write_user_profile,
    )
    from db import (
        MAX_PAGE_SIZE,
        connect_ro,
        get_book,
        get_health,
        get_moods,
        query_books,
    )
    from llm import run_chat


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    warmup_retriever()
    yield

app = FastAPI(title="Bestsellers RecSys API", lifespan=lifespan)

_raw_origins = os.environ.get(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
)
allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=40)
    session_id: str | None = Field(
        default=None,
        min_length=8,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$",
    )


def extract_client_ip(request: Request) -> str | None:
    """Return proxy-appended caller IP from X-Forwarded-For, falling back to socket host."""
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        ips = [part.strip() for part in forwarded_for.split(",") if part.strip()]
        if ips:
            # Behind a single trusted proxy (e.g., direct Cloud Run), the rightmost entry is
            # appended by the proxy; leftmost entries can be client-spoofed.
            return ips[-1]
    return request.client.host if request.client else None

@app.get("/api/health")
def health() -> dict[str, Any]:
    with closing(connect_ro()) as conn:
        return get_health(conn)


@app.get("/api/moods")
def list_moods() -> dict[str, list[str]]:
    with closing(connect_ro()) as conn:
        return get_moods(conn)


@app.get("/api/books")
def list_books(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=MAX_PAGE_SIZE),
    sort_by: str | None = Query(default=None),
    sort_dir: str = Query(default="asc"),
    q: str | None = Query(default=None),
    mood: list[str] | None = Query(default=None),
    category: str | None = Query(default=None),
    cat8_single: str | None = Query(default=None),
    cat100_single: str | None = Query(default=None),
    perceived_pace: str | None = Query(default=None),
    plot_pace: str | None = Query(default=None),
    first_author: str | None = Query(default=None),
    valence_min: float | None = Query(default=None),
    valence_max: float | None = Query(default=None),
    arousal_min: float | None = Query(default=None),
    arousal_max: float | None = Query(default=None),
) -> dict[str, Any]:
    filters = {
        "category": category,
        "cat8_single": cat8_single,
        "cat100_single": cat100_single,
        "perceived_pace": perceived_pace,
        "plot_pace": plot_pace,
        "first_author": first_author,
    }
    try:
        with closing(connect_ro()) as conn:
            return query_books(
                conn,
                page=page,
                page_size=page_size,
                sort_by=sort_by,
                sort_dir=sort_dir,
                q=q,
                moods=mood,
                filters=filters,
                valence_min=valence_min,
                valence_max=valence_max,
                arousal_min=arousal_min,
                arousal_max=arousal_max,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/books/{book_id}")
def book_detail(book_id: int) -> dict[str, Any]:
    with closing(connect_ro()) as conn:
        book = get_book(conn, book_id)
    if book is None:
        raise HTTPException(status_code=404, detail="Book not found")
    return book


@app.post("/api/chat")
def chat(
    payload: ChatRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Authenticated, quota-limited grounded chat endpoint (no history-read API in v1)."""
    user = verify_firebase_token(authorization)
    if payload.messages[-1].role != "user":
        raise HTTPException(
            status_code=400, detail="Last message in conversation must be from 'user'"
        )

    session_id = payload.session_id or str(uuid4())
    # Count only user turns so prepended welcome assistant messages do not skew indexing.
    turn_index = sum(1 for m in payload.messages if m.role == "user") - 1
    client_ip = extract_client_ip(request)

    firestore_db = get_firestore_client()
    quota = check_and_increment_quota(firestore_db, user, client_ip=client_ip)
    write_user_profile(firestore_db, user)

    llm_messages = [{"role": m.role, "content": m.content} for m in payload.messages]
    try:
        with closing(connect_ro()) as conn:
            result = run_chat(llm_messages, conn=conn)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    log_chat_turn(
        firestore_db,
        user,
        session_id=session_id,
        turn_index=turn_index,
        client_ip=client_ip,
        user_message=payload.messages[-1].content,
        assistant_reply=result["reply"],
        book_cards=result["book_cards"],
        tools_used=result["tools_used"],
        model=result["model"],
        date_str=quota["date"],
    )

    return {
        "reply": result["reply"],
        "book_cards": result["book_cards"],
        "quota": quota,
        "session_id": session_id,
    }
