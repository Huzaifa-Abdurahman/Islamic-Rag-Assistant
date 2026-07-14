"""
database.py — Private per-owner chat history
Primary: DynamoDB (filtered by owner_id)
Fallback: local JSON files under .chat_history/ (also per-owner)
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import boto3
from boto3.dynamodb.conditions import Attr, Key

from config import AWS_REGION, DYNAMO_TABLE

_table = None
LOCAL_DIR = Path(os.getenv("CHAT_HISTORY_DIR", "./.chat_history"))


def get_table():
    global _table
    if _table is not None:
        return _table
    try:
        dynamodb = boto3.resource("dynamodb", region_name=AWS_REGION)
        existing = [t.name for t in dynamodb.tables.all()]
        if DYNAMO_TABLE not in existing:
            t = dynamodb.create_table(
                TableName=DYNAMO_TABLE,
                KeySchema=[
                    {"AttributeName": "session_id", "KeyType": "HASH"},
                    {"AttributeName": "timestamp", "KeyType": "RANGE"},
                ],
                AttributeDefinitions=[
                    {"AttributeName": "session_id", "AttributeType": "S"},
                    {"AttributeName": "timestamp", "AttributeType": "S"},
                ],
                BillingMode="PAY_PER_REQUEST",
            )
            t.wait_until_exists()
            _table = t
        else:
            _table = dynamodb.Table(DYNAMO_TABLE)
        return _table
    except Exception:
        return None


def _local_owner_dir(owner_id: str) -> Path:
    safe = "".join(c for c in owner_id if c.isalnum() or c in "-_")[:80] or "anon"
    d = LOCAL_DIR / safe
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_local(owner_id: str, session_id: str, title: str, messages: list) -> None:
    path = _local_owner_dir(owner_id) / f"{session_id}.json"
    payload = {
        "session_id": session_id,
        "owner_id": owner_id,
        "title": title,
        "messages": messages,
        "date_label": datetime.utcnow().strftime("%b %d"),
        "updated_at": datetime.utcnow().isoformat() + "Z",
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _load_local_all(owner_id: str) -> list:
    d = _local_owner_dir(owner_id)
    items = []
    for path in d.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("owner_id") == owner_id:
                items.append(data)
        except Exception:
            continue
    return sorted(items, key=lambda x: x.get("updated_at", ""), reverse=True)[:30]


def _load_local_chat(owner_id: str, session_id: str) -> list:
    path = _local_owner_dir(owner_id) / f"{session_id}.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("owner_id") != owner_id:
            return []
        return data.get("messages", [])
    except Exception:
        return []


def save_chat(session_id: str, title: str, messages: list, owner_id: str = "") -> None:
    owner_id = (owner_id or "").strip()
    if not owner_id or not session_id:
        return

    t = get_table()
    if not t:
        _save_local(owner_id, session_id, title, messages)
        return
    try:
        t.put_item(
            Item={
                "session_id": session_id,
                "timestamp": "latest",
                "owner_id": owner_id,
                "title": title,
                "messages": json.dumps(messages, ensure_ascii=False),
                "date_label": datetime.utcnow().strftime("%b %d"),
            }
        )
    except Exception:
        _save_local(owner_id, session_id, title, messages)


def load_all_chats(owner_id: str = "") -> list:
    """Return ONLY this owner's chats — never a global scan of everyone."""
    owner_id = (owner_id or "").strip()
    if not owner_id:
        return []

    t = get_table()
    if not t:
        return _load_local_all(owner_id)

    try:
        items = t.scan(
            FilterExpression=Attr("owner_id").eq(owner_id)
        ).get("Items", [])
        seen, unique = {}, []
        for item in items:
            sid = item.get("session_id", "")
            if not sid or sid in seen:
                continue
            seen[sid] = True
            unique.append(item)
        return sorted(
            unique, key=lambda x: x.get("date_label", ""), reverse=True
        )[:30]
    except Exception:
        return _load_local_all(owner_id)


def load_chat(session_id: str, owner_id: str = "") -> list:
    """Load a chat only if it belongs to this owner."""
    owner_id = (owner_id or "").strip()
    session_id = (session_id or "").strip()
    if not owner_id or not session_id:
        return []

    t = get_table()
    if not t:
        return _load_local_chat(owner_id, session_id)

    try:
        items = t.query(
            KeyConditionExpression=Key("session_id").eq(session_id)
        ).get("Items", [])
        if not items:
            return _load_local_chat(owner_id, session_id)
        item = items[0]
        # Privacy gate — reject chats that belong to someone else
        if item.get("owner_id") and item.get("owner_id") != owner_id:
            return []
        # Legacy rows without owner_id: do not expose to others
        if not item.get("owner_id"):
            return []
        return json.loads(item.get("messages", "[]"))
    except Exception:
        return _load_local_chat(owner_id, session_id)
