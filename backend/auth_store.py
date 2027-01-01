"""Firebase Auth verification, daily quota enforcement, and write-only Firestore logging."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import ipaddress
import os
from typing import Any

from fastapi import HTTPException
import firebase_admin
from firebase_admin import auth as firebase_auth
from firebase_admin import firestore as firebase_firestore

DEFAULT_ANON_DAILY_CHAT_LIMIT = 5
DEFAULT_AUTH_DAILY_CHAT_LIMIT = 25
DEFAULT_ANON_IP_MULTIPLIER = 4
DEFAULT_IP_USAGE_TTL_DAYS = 7


@dataclass(frozen=True)
class AuthUser:
    uid: str
    provider: str
    is_anonymous: bool
    email: str | None = None
    display_name: str | None = None


def get_anon_daily_limit() -> int:
    return int(os.environ.get("ANON_DAILY_CHAT_LIMIT", DEFAULT_ANON_DAILY_CHAT_LIMIT))


def get_auth_daily_limit() -> int:
    return int(os.environ.get("AUTH_DAILY_CHAT_LIMIT", DEFAULT_AUTH_DAILY_CHAT_LIMIT))


def daily_limit_for_user(user: AuthUser) -> int:
    return get_anon_daily_limit() if user.is_anonymous else get_auth_daily_limit()

def get_anon_ip_daily_limit() -> int:
    raw = os.environ.get("ANON_IP_DAILY_CHAT_LIMIT")
    if raw is not None and raw.strip():
        return int(raw)
    return get_anon_daily_limit() * DEFAULT_ANON_IP_MULTIPLIER


def normalize_ip_bucket(client_ip: str | None) -> str | None:
    """Normalize IPv4, IPv4-mapped IPv6, and IPv6 /64 prefixes into a bucket key."""
    if not client_ip:
        return None
    raw = client_ip.strip()
    if not raw:
        return None
    try:
        addr = ipaddress.ip_address(raw)
    except ValueError:
        # Preserve non-IP test hosts (e.g., Starlette TestClient's "testclient").
        return raw.lower()
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return str(addr.ipv4_mapped)
        return str(ipaddress.ip_network(f"{addr}/64", strict=False))
    return str(addr)


def hash_ip_bucket(bucket: str) -> str:
    """Return a truncated salted SHA-256 hex digest for Firestore document keys."""
    salt = os.environ.get("IP_HASH_SALT", "")
    return hashlib.sha256(f"{salt}:{bucket}".encode("utf-8")).hexdigest()[:32]

def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def today_utc() -> str:
    return _utc_now().strftime("%Y-%m-%d")


def _ensure_firebase_app() -> firebase_admin.App:
    """Initialize the default Firebase Admin app lazily using ADC / env config."""
    if not firebase_admin._apps:
        return firebase_admin.initialize_app()
    return firebase_admin.get_app()


def get_firestore_client() -> Any:
    """Return a Firestore client for the default Firebase Admin app."""
    _ensure_firebase_app()
    return firebase_firestore.client()


def extract_bearer_token(authorization: str | None) -> str:
    """Extract the raw JWT from an 'Authorization: Bearer <token>' header."""
    if not authorization:
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=401, detail="Authorization header must be 'Bearer <token>'"
        )
    return parts[1].strip()


def verify_firebase_token(authorization: str | None) -> AuthUser:
    """Verify a Firebase ID token and classify anonymous vs authenticated users."""
    token = extract_bearer_token(authorization)
    _ensure_firebase_app()
    try:
        decoded = firebase_auth.verify_id_token(token)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=401, detail="Invalid or expired authentication token"
        ) from exc

    uid = decoded.get("uid") or decoded.get("user_id")
    if not uid or not isinstance(uid, str):
        raise HTTPException(status_code=401, detail="Token missing user identifier")

    firebase_info = decoded.get("firebase") or {}
    provider = str(firebase_info.get("sign_in_provider") or "").strip().lower()
    # Treat missing/unknown provider conservatively as anonymous.
    is_anonymous = provider == "anonymous" or not provider

    return AuthUser(
        uid=uid,
        provider=provider or "anonymous",
        is_anonymous=is_anonymous,
        email=decoded.get("email"),
        display_name=decoded.get("name"),
    )


def check_and_increment_quota(
    db: Any,
    user: AuthUser,
    *,
    date_str: str | None = None,
    client_ip: str | None = None,
) -> dict[str, Any]:
    """Enforce per-UID quota and (for anonymous users) a 3x per-IP daily quota."""
    day = date_str or today_utc()
    limit = daily_limit_for_user(user)
    usage_ref = (
        db.collection("users").document(user.uid).collection("usage").document(day)
    )

    snapshot = usage_ref.get()
    current_data = snapshot.to_dict() if snapshot.exists else {}
    current_count = int((current_data or {}).get("count", 0))

    if current_count >= limit:
        detail = (
            f"Daily chat limit reached ({limit}/day). "
            "Sign in with Google for a higher limit."
            if user.is_anonymous
            else f"Daily chat limit reached ({limit}/day). Please try again tomorrow."
        )
        raise HTTPException(status_code=429, detail=detail)

    ip_usage_ref = None
    ip_hash: str | None = None
    current_ip_count = 0
    ip_limit = 0
    ip_bucket = normalize_ip_bucket(client_ip) if user.is_anonymous else None

    if ip_bucket is not None:
        ip_limit = get_anon_ip_daily_limit()
        ip_hash = hash_ip_bucket(ip_bucket)
        ip_usage_ref = db.collection("ip_usage").document(f"{day}_{ip_hash}")
        ip_snapshot = ip_usage_ref.get()
        ip_data = ip_snapshot.to_dict() if ip_snapshot.exists else {}
        current_ip_count = int((ip_data or {}).get("count", 0))

        if current_ip_count >= ip_limit:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Daily guest chat limit reached for this network ({ip_limit}/day). "
                    "Sign in with Google for your own daily limit."
                ),
            )

    now = _utc_now()
    now_iso = now.isoformat()
    new_count = current_count + 1
    usage_ref.set(
        {
            "date": day,
            "count": new_count,
            "limit": limit,
            "is_anonymous": user.is_anonymous,
            "provider": user.provider,
            "updated_at": now_iso,
        },
        merge=True,
    )

    if ip_usage_ref is not None and ip_hash is not None:
        ip_usage_ref.set(
            {
                "date": day,
                "count": current_ip_count + 1,
                "limit": ip_limit,
                "ip_hash": ip_hash,
                "client_ip": client_ip,
                "updated_at": now_iso,
                "expires_at": now + timedelta(days=DEFAULT_IP_USAGE_TTL_DAYS),
            },
            merge=True,
        )

    return {
        "date": day,
        "used": new_count,
        "limit": limit,
        "remaining": max(0, limit - new_count),
    }

def write_user_profile(db: Any, user: AuthUser) -> None:
    """Upsert basic user profile metadata at users/{uid} (write-only for v1)."""
    profile: dict[str, Any] = {
        "uid": user.uid,
        "provider": user.provider,
        "is_anonymous": user.is_anonymous,
        "last_seen_at": _utc_now().isoformat(),
    }
    if user.email:
        profile["email"] = user.email
    if user.display_name:
        profile["display_name"] = user.display_name
    db.collection("users").document(user.uid).set(profile, merge=True)


def log_chat_turn(
    db: Any,
    user: AuthUser,
    *,
    session_id: str,
    turn_index: int,
    client_ip: str | None = None,
    user_message: str,
    assistant_reply: str,
    book_cards: list[dict[str, Any]],
    tools_used: list[str],
    model: str,
    date_str: str | None = None,
) -> None:
    """Append a chat turn to conversations/{session_id}/messages (write-only in v1)."""
    day = date_str or today_utc()
    now_iso = _utc_now().isoformat()

    conv_ref = db.collection("conversations").document(session_id)
    conv_data: dict[str, Any] = {
        "session_id": session_id,
        "participant_uids": firebase_firestore.ArrayUnion([user.uid]),
        "last_uid": user.uid,
        "last_turn_index": turn_index,
        "date": day,
        "updated_at": now_iso,
    }
    if turn_index == 0:
        conv_data["created_at"] = now_iso
    conv_ref.set(conv_data, merge=True)

    record: dict[str, Any] = {
        "session_id": session_id,
        "turn_index": turn_index,
        "uid": user.uid,
        "client_ip": client_ip,
        "user_message": user_message,
        "assistant_reply": assistant_reply,
        "book_cards": book_cards,
        "tools_used": tools_used,
        "model": model,
        "provider": user.provider,
        "is_anonymous": user.is_anonymous,
        "date": day,
        "created_at": now_iso,
    }
    conv_ref.collection("messages").add(record)