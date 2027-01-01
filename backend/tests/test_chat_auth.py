"""Offline tests for Firebase Auth, rate limiting, Firestore logging, and LLM orchestration."""

import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import anthropic
import firebase_admin
from firebase_admin import auth as firebase_auth
from firebase_admin import firestore as firebase_firestore
from fastapi.testclient import TestClient
import pytest

import auth_store
import llm
from main import app


class FakeSnapshot:
    def __init__(self, data: dict[str, Any] | None) -> None:
        self._data = data
        self.exists = data is not None

    def to_dict(self) -> dict[str, Any] | None:
        return dict(self._data) if self._data is not None else None

class FakeArrayUnion:
    def __init__(self, values: list[Any]) -> None:
        self.values = list(values)


class FakeDocumentRef:
    def __init__(self, store: dict[str, dict[str, Any]], path: str) -> None:
        self._store = store
        self._path = path

    def get(self) -> FakeSnapshot:
        return FakeSnapshot(self._store.get(self._path))

    def set(self, data: dict[str, Any], merge: bool = False) -> None:
        target = (
            dict(self._store[self._path])
            if (merge and self._path in self._store)
            else {}
        )
        for key, value in data.items():
            if isinstance(value, FakeArrayUnion):
                existing = list(target.get(key, []))
                for item in value.values:
                    if item not in existing:
                        existing.append(item)
                target[key] = existing
            else:
                target[key] = value
        self._store[self._path] = target

    def collection(self, name: str) -> "FakeCollectionRef":
        return FakeCollectionRef(self._store, f"{self._path}/{name}")


class FakeCollectionRef:
    def __init__(self, store: dict[str, dict[str, Any]], path: str) -> None:
        self._store = store
        self._path = path

    def document(self, doc_id: str) -> FakeDocumentRef:
        return FakeDocumentRef(self._store, f"{self._path}/{doc_id}")

    def add(self, data: dict[str, Any]) -> FakeDocumentRef:
        idx = sum(1 for k in self._store if k.startswith(f"{self._path}/")) + 1
        ref = FakeDocumentRef(self._store, f"{self._path}/msg-{idx}")
        ref.set(data)
        return ref


class FakeFirestore:
    def __init__(self) -> None:
        self.docs: dict[str, dict[str, Any]] = {}

    def collection(self, name: str) -> FakeCollectionRef:
        return FakeCollectionRef(self.docs, name)


def _text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def _tool_use_block(call_id: str, name: str, tool_input: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=tool_input)


def _fake_response(content: list[SimpleNamespace], stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(content=content, stop_reason=stop_reason)


class FakeAnthropicMessages:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        if not self._responses:
            return _fake_response([_text_block("Default grounded reply.")])
        return self._responses.pop(0)


class FakeAnthropicClient:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.messages = FakeAnthropicMessages(responses)


@pytest.fixture
def fake_db() -> FakeFirestore:
    return FakeFirestore()


@pytest.fixture
def mock_firebase(fake_db: FakeFirestore, monkeypatch: pytest.MonkeyPatch) -> FakeFirestore:
    tokens = {
        "anon-token": {
            "uid": "anon-user-1",
            "firebase": {"sign_in_provider": "anonymous"},
        },
        "anon-token-2": {
            "uid": "anon-user-2",
            "firebase": {"sign_in_provider": "anonymous"},
        },
        "anon-token-3": {
            "uid": "anon-user-3",
            "firebase": {"sign_in_provider": "anonymous"},
        },
        "anon-token-4": {
            "uid": "anon-user-4",
            "firebase": {"sign_in_provider": "anonymous"},
        },
        "google-token": {
            "uid": "google-user-1",
            "email": "reader@example.com",
            "name": "Ada Reader",
            "firebase": {"sign_in_provider": "google.com"},
        },
    }

    def fake_verify_id_token(token: str) -> dict[str, Any]:
        if token not in tokens:
            raise ValueError("Invalid token")
        return tokens[token]

    monkeypatch.setattr(firebase_admin, "initialize_app", lambda *a, **kw: SimpleNamespace(name="[DEFAULT]"))
    monkeypatch.setattr(firebase_admin, "_apps", {"[DEFAULT]": SimpleNamespace(name="[DEFAULT]")})
    monkeypatch.setattr(firebase_auth, "verify_id_token", fake_verify_id_token)
    monkeypatch.setattr(firebase_firestore, "client", lambda: fake_db)
    monkeypatch.setattr(firebase_firestore, "ArrayUnion", FakeArrayUnion)
    return fake_db


def test_missing_or_invalid_bearer_token_returns_401(
    client: TestClient, mock_firebase: FakeFirestore
) -> None:
    payload = {"messages": [{"role": "user", "content": "Recommend a mystery book."}]}

    # Missing header
    resp = client.post("/api/chat", json=payload)
    assert resp.status_code == 401

    # Malformed scheme
    resp = client.post("/api/chat", json=payload, headers={"Authorization": "Basic abc"})
    assert resp.status_code == 401

    # Invalid Firebase token
    resp = client.post("/api/chat", json=payload, headers={"Authorization": "Bearer bad-token"})
    assert resp.status_code == 401


def test_anonymous_quota_limit_and_429(
    client: TestClient,
    mock_firebase: FakeFirestore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    monkeypatch.setenv("ANON_DAILY_CHAT_LIMIT", "2")
    monkeypatch.setattr(
        llm.anthropic,
        "Anthropic",
        lambda api_key: FakeAnthropicClient([_fake_response([_text_block("Grounded answer.")])]),
    )

    headers = {"Authorization": "Bearer anon-token"}
    body = {"messages": [{"role": "user", "content": "Dark sci-fi books?"}]}

    r1 = client.post("/api/chat", json=body, headers=headers)
    assert r1.status_code == 200
    assert r1.json()["quota"]["used"] == 1
    assert r1.json()["quota"]["limit"] == 2
    assert r1.json()["quota"]["remaining"] == 1

    r2 = client.post("/api/chat", json=body, headers=headers)
    assert r2.status_code == 200
    assert r2.json()["quota"]["used"] == 2
    assert r2.json()["quota"]["remaining"] == 0

    r3 = client.post("/api/chat", json=body, headers=headers)
    assert r3.status_code == 429
    assert "Google" in r3.json()["detail"]


def test_google_user_gets_higher_daily_limit(
    client: TestClient,
    mock_firebase: FakeFirestore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    monkeypatch.setenv("ANON_DAILY_CHAT_LIMIT", "2")
    monkeypatch.setenv("AUTH_DAILY_CHAT_LIMIT", "25")
    monkeypatch.setattr(
        llm.anthropic,
        "Anthropic",
        lambda api_key: FakeAnthropicClient([_fake_response([_text_block("Hello reader.")])]),
    )

    headers = {"Authorization": "Bearer google-token"}
    body = {"messages": [{"role": "user", "content": "Give me a hopeful read."}]}

    resp = client.post("/api/chat", json=body, headers=headers)
    assert resp.status_code == 200
    quota = resp.json()["quota"]
    assert quota["limit"] == 25
    assert quota["used"] == 1
    assert quota["remaining"] == 24


def test_firestore_write_only_logs_and_no_history_read_endpoint(
    client: TestClient,
    mock_firebase: FakeFirestore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    fake_client = FakeAnthropicClient(
        [
            _fake_response(
                [_tool_use_block("tc-1", "query_catalog_sql", {"first_author": "Ada Lovelace", "limit": 2})],
                stop_reason="tool_use",
            ),
            _fake_response([_text_block("I found Signal Beyond Orion by Ada Lovelace.")]),
        ]
    )
    monkeypatch.setattr(llm.anthropic, "Anthropic", lambda api_key: fake_client)

    resp = client.post(
        "/api/chat",
        json={
            "session_id": "test-session-001",
            "messages": [{"role": "user", "content": "Books by Ada Lovelace?"}],
        },
        headers={
            "Authorization": "Bearer google-token",
            "X-Forwarded-For": "203.0.113.9, 198.51.100.42",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["session_id"] == "test-session-001"
    assert "Signal Beyond Orion" in data["reply"]
    assert len(data["book_cards"]) == 2

    # User profile metadata written to users/{uid}
    profile = mock_firebase.docs["users/google-user-1"]
    assert profile["uid"] == "google-user-1"
    assert profile["provider"] == "google.com"
    assert profile["is_anonymous"] is False
    assert profile["email"] == "reader@example.com"
    assert profile["display_name"] == "Ada Reader"
    assert "last_seen_at" in profile

    # Usage doc written to users/{uid}/usage/{YYYY-MM-DD}
    day = auth_store.today_utc()
    usage = mock_firebase.docs[f"users/google-user-1/usage/{day}"]
    assert usage["count"] == 1
    assert usage["limit"] == 25

    # Parent conversation doc written to conversations/{session_id}
    conv_doc = mock_firebase.docs["conversations/test-session-001"]
    assert conv_doc["session_id"] == "test-session-001"
    assert conv_doc["participant_uids"] == ["google-user-1"]
    assert conv_doc["last_uid"] == "google-user-1"
    assert conv_doc["last_turn_index"] == 0
    assert "created_at" in conv_doc
    assert "updated_at" in conv_doc

    # Chat turn log written to conversations/{session_id}/messages/{id}
    msg_doc = mock_firebase.docs["conversations/test-session-001/messages/msg-1"]
    assert msg_doc["session_id"] == "test-session-001"
    assert msg_doc["turn_index"] == 0
    assert msg_doc["uid"] == "google-user-1"
    assert msg_doc["client_ip"] == "198.51.100.42"
    assert msg_doc["user_message"] == "Books by Ada Lovelace?"
    assert msg_doc["assistant_reply"] == "I found Signal Beyond Orion by Ada Lovelace."
    assert msg_doc["tools_used"] == ["query_catalog_sql"]
    assert msg_doc["model"] == "claude-haiku-5-5"
    assert len(msg_doc["book_cards"]) == 2
    assert "created_at" in msg_doc
    assert "users/google-user-1/messages/msg-1" not in mock_firebase.docs

    # No history-read endpoint is exposed in v1.
    route_paths = {route.path for route in app.routes}
    assert "/api/chat" in route_paths
    assert client.get("/api/chat").status_code == 405
    assert client.get("/api/history").status_code == 404
    assert client.get("/api/messages").status_code == 404


def test_tool_routing_all_three_tools(
    catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CATALOG_DB_PATH", str(catalog_db))

    # 1. search_books_hybrid via fake rag module
    fake_rag = ModuleType("rag")
    fake_rag.search_books_hybrid = lambda query, top_k=8: [  # type: ignore[attr-defined]
        {
            "hpl_index": 5,
            "title": "Signal Beyond Orion",
            "first_author": "Ada Lovelace",
            "category": "fiction",
            "year": 2024,
        }
    ]
    monkeypatch.setitem(sys.modules, "rag", fake_rag)

    payload, cards = llm.dispatch_tool("search_books_hybrid", {"query": "quantum space", "top_k": 3})
    assert payload["results"][0]["title"] == "Signal Beyond Orion"
    assert cards[0]["hpl_index"] == 5
    assert cards[0]["year"] == 2024

    # 2. query_catalog_sql structured filter and group_by aggregation
    sql_payload, sql_cards = llm.dispatch_tool("query_catalog_sql", {"first_author": "Ada", "limit": 5})
    assert sql_payload["total"] == 3
    assert len(sql_cards) == 3

    agg_payload, agg_cards = llm.dispatch_tool("query_catalog_sql", {"group_by": "category"})
    assert agg_payload["group_by"] == "category"
    assert sum(b["count"] for b in agg_payload["buckets"]) == 25
    assert agg_cards == []

    # Invalid group_by rejected safely
    bad_payload, _ = llm.dispatch_tool("query_catalog_sql", {"group_by": "description; DROP TABLE books"})
    assert "error" in bad_payload

    # 3. recommend_with_sasrec via fake sasrec module
    called_seed_ids: list[list[int]] = []
    fake_sasrec = ModuleType("sasrec")

    def fake_recommend(seed_ids: list[int], top_k: int = 8) -> list[dict[str, Any]]:
        called_seed_ids.append(seed_ids)
        return [{"hpl_index": 2, "title": "Synthetic Book 02", "first_author": "Ada Lovelace"}]

    fake_sasrec.recommend_from_ids = fake_recommend  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sasrec", fake_sasrec)

    rec_payload, rec_cards = llm.dispatch_tool(
        "recommend_with_sasrec", {"seed_titles": ["Signal Beyond Orion", "No Such Title"]}
    )
    assert called_seed_ids == [[5]]
    assert rec_payload["matched_seeds"] == [{"hpl_index": 5, "title": "Signal Beyond Orion"}]
    assert rec_payload["unmatched_titles"] == ["No Such Title"]
    assert rec_cards[0]["hpl_index"] == 2

    # Zero valid matches asks for clarification and does NOT call SASRec
    called_seed_ids.clear()
    empty_payload, empty_cards = llm.dispatch_tool(
        "recommend_with_sasrec", {"seed_titles": ["Completely Nonexistent Book"]}
    )
    assert called_seed_ids == []
    assert empty_payload["matched_seeds"] == []
    assert empty_payload["recommendations"] == []
    assert "clarify" in empty_payload["message"].lower()
    assert empty_cards == []


def test_tool_call_loop_terminates_at_max_three_rounds(
    catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CATALOG_DB_PATH", str(catalog_db))
    # Every response keeps requesting a tool call.
    infinite_tools = [
        _fake_response(
            [_tool_use_block(f"tc-{i}", "query_catalog_sql", {"limit": 1})],
            stop_reason="tool_use",
        )
        for i in range(5)
    ]
    fake_client = FakeAnthropicClient(infinite_tools)

    result = llm.run_chat(
        [{"role": "user", "content": "Keep searching forever"}],
        client=fake_client,
    )

    assert len(fake_client.messages.calls) == llm.MAX_TOOL_ROUNDS == 3
    assert len(result["tools_used"]) == 3
    assert "tool-call limit" in result["reply"].lower()


def test_prompt_caching_ephemeral_and_model_settings(
    catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CATALOG_DB_PATH", str(catalog_db))
    fake_client = FakeAnthropicClient([_fake_response([_text_block("Cached!")])])

    llm.run_chat([{"role": "user", "content": "Hi"}], client=fake_client)

    call = fake_client.messages.calls[0]
    assert call["model"] == "claude-haiku-5-5"
    assert call["max_tokens"] == 800
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert call["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert [t["name"] for t in call["tools"]] == [
        "search_books_hybrid",
        "query_catalog_sql",
        "recommend_with_sasrec",
    ]


def test_anthropic_api_key_env_file_fallback_and_fail_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY_FILE", raising=False)

    # Missing key fails fast
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        llm.resolve_anthropic_api_key()

    # Env var wins
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-from-env")
    assert llm.resolve_anthropic_api_key() == "sk-ant-from-env"
    client_from_env = llm.get_anthropic_client()
    assert isinstance(client_from_env, anthropic.Anthropic)

    # Optional file fallback when env var is unset
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    key_file = tmp_path / "anthropic_key"
    key_file.write_text("sk-ant-from-file\n", encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY_FILE", str(key_file))
    assert llm.resolve_anthropic_api_key() == "sk-ant-from-file"

    # Missing file path fails fast
    monkeypatch.setenv("ANTHROPIC_API_KEY_FILE", str(tmp_path / "does_not_exist"))
    with pytest.raises(RuntimeError, match="missing file"):
        llm.resolve_anthropic_api_key()


def test_conversation_continuity_across_uid_switch_and_ip_fallback(
    client: TestClient,
    mock_firebase: FakeFirestore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    monkeypatch.setattr(
        llm.anthropic,
        "Anthropic",
        lambda api_key: FakeAnthropicClient([_fake_response([_text_block("Reply.")])]),
    )

    # Turn 0 as anonymous user with X-Forwarded-For
    r1 = client.post(
        "/api/chat",
        json={
            "session_id": "shared-session-001",
            "messages": [{"role": "user", "content": "First question"}],
        },
        headers={
            "Authorization": "Bearer anon-token",
            "X-Forwarded-For": "198.51.100.10",
        },
    )
    assert r1.status_code == 200

    # Turn 1 as Google user without X-Forwarded-For (falls back to socket host)
    r2 = client.post(
        "/api/chat",
        json={
            "session_id": "shared-session-001",
            "messages": [
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "Reply."},
                {"role": "user", "content": "Second question"},
            ],
        },
        headers={"Authorization": "Bearer google-token"},
    )
    assert r2.status_code == 200

    conv_doc = mock_firebase.docs["conversations/shared-session-001"]
    assert conv_doc["participant_uids"] == ["anon-user-1", "google-user-1"]
    assert conv_doc["last_uid"] == "google-user-1"
    assert conv_doc["last_turn_index"] == 1

    m1 = mock_firebase.docs["conversations/shared-session-001/messages/msg-1"]
    assert (m1["uid"], m1["is_anonymous"], m1["turn_index"], m1["client_ip"]) == (
        "anon-user-1",
        True,
        0,
        "198.51.100.10",
    )

    m2 = mock_firebase.docs["conversations/shared-session-001/messages/msg-2"]
    assert (m2["uid"], m2["is_anonymous"], m2["turn_index"], m2["client_ip"]) == (
        "google-user-1",
        False,
        1,
        "testclient",
    )

    # Path separators and overly short session IDs are rejected
    bad = client.post(
        "/api/chat",
        json={
            "session_id": "bad/path",
            "messages": [{"role": "user", "content": "Hi"}],
        },
        headers={"Authorization": "Bearer anon-token"},
    )
    assert bad.status_code == 422

def test_anonymous_ip_quota_3x_and_normalization(
    client: TestClient,
    mock_firebase: FakeFirestore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    monkeypatch.setenv("ANON_DAILY_CHAT_LIMIT", "2")  # 3x IP limit = 6
    monkeypatch.setenv("IP_HASH_SALT", "test-salt")
    monkeypatch.setattr(
        llm.anthropic,
        "Anthropic",
        lambda api_key: FakeAnthropicClient([_fake_response([_text_block("Reply.")])]),
    )

    body = {"messages": [{"role": "user", "content": "Sci-fi pick?"}]}
    shared_ipv4 = "198.51.100.55"
    mapped_ipv6 = "::ffff:198.51.100.55"

    # Three distinct anonymous UIDs exhaust 2 messages each = 6 total on the same IP.
    for idx, token in enumerate(("anon-token", "anon-token-2", "anon-token-3")):
        ip_header = mapped_ipv6 if idx == 2 else shared_ipv4
        headers = {"Authorization": f"Bearer {token}", "X-Forwarded-For": ip_header}
        assert client.post("/api/chat", json=body, headers=headers).status_code == 200
        assert client.post("/api/chat", json=body, headers=headers).status_code == 200

    # Confirm raw IP is not used in the document key and TTL timestamp is set.
    day = auth_store.today_utc()
    expected_key = f"ip_usage/{day}_{auth_store.hash_ip_bucket(shared_ipv4)}"
    ip_doc = mock_firebase.docs[expected_key]
    assert ip_doc["count"] == 6
    assert ip_doc["limit"] == 6
    assert shared_ipv4 not in expected_key
    assert ip_doc["expires_at"].tzinfo is not None

    # A 4th fresh anonymous UID on the same IP is blocked by the 3x network cap
    # without creating or incrementing its per-UID usage document.
    blocked = client.post(
        "/api/chat",
        json=body,
        headers={"Authorization": "Bearer anon-token-4", "X-Forwarded-For": shared_ipv4},
    )
    assert blocked.status_code == 429
    assert "network" in blocked.json()["detail"].lower()
    assert f"users/anon-user-4/usage/{day}" not in mock_firebase.docs
    assert mock_firebase.docs[expected_key]["count"] == 6

    # Signed-in user on the same IP bypasses the anonymous IP cap.
    signed_in = client.post(
        "/api/chat",
        json=body,
        headers={"Authorization": "Bearer google-token", "X-Forwarded-For": shared_ipv4},
    )
    assert signed_in.status_code == 200

    # Native IPv6 privacy addresses within the same /64 collapse to one bucket.
    assert (
        auth_store.normalize_ip_bucket("2001:db8:abcd:1234::1")
        == auth_store.normalize_ip_bucket("2001:db8:abcd:1234:aaaa:bbbb:cccc:dddd")
        == "2001:db8:abcd:1234::/64"
    )
    assert auth_store.normalize_ip_bucket(mapped_ipv6) == shared_ipv4
    assert auth_store.normalize_ip_bucket(None) is None

    # Explicit env override takes precedence over the 3x default.
    monkeypatch.setenv("ANON_IP_DAILY_CHAT_LIMIT", "10")
    assert auth_store.get_anon_ip_daily_limit() == 10